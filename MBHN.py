# import os
# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import os.path
import random
import mne
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.autograd import Variable
import scipy.io as scio
from sklearn.model_selection import KFold
import time
from scipy import signal
import os
import math
import pywt
import pywt.data
import torch
from torch import nn
from functools import partial
import torch.nn.functional as F
from einops import rearrange



SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.cuda.manual_seed(SEED)
RANDOM_STATE = SEED
BATCH_SIZE = 100
EPOCHS = 400
LEARNING_RATE = 0.005
CHANS = 21
SAMPLES = 170

# Python 3.10 , torch 2.0
# -------------------------------------------Building-Model-start------------------------------------------- #
# MBK-CNN A+B+C+D+CAK+SENet(2层)  (混合注意力)

class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class CSKConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, M=3):
        super(CSKConv, self).__init__()
        Kernel_List = [100, 50, 25]
        self.M = M
        self.out_channels = out_channels
        self.convs = nn.ModuleList([])
        for i in range(M):
            kernel = Kernel_List[i]
            self.convs.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=(1, kernel), stride=stride, padding='same', bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=False)
            ))
        self.fcs = nn.ModuleList([])
        for i in range(M):
            self.fcs.append(nn.Sequential(
                nn.Conv2d(out_channels, 1, kernel_size=(1, 1)),
                nn.Flatten(),
                nn.Linear(21, 1),
                nn.Linear(1, 21)
            ))
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        batachlen = len(x)
        for i, conv in enumerate(self.convs):
            fea = conv(x).unsqueeze(dim=1)
            if i == 0:
                feas = fea
            else:
                feas = torch.cat([feas, fea], dim=1)
        fea_U = torch.sum(feas, dim=1)
        fea_s = fea_U.mean(-1)
        fea_s = fea_s.unsqueeze(-1)
        for i, fc in enumerate(self.fcs):
            vector = fc(fea_s).unsqueeze(dim=1)
            if i == 0:
                attention_vectors = vector
            else:
                attention_vectors = torch.cat([attention_vectors, vector], dim=1)
        attention_vectors = self.softmax(attention_vectors)
        attention_vectors = attention_vectors.reshape(batachlen, 3, 1, 21, 1)
        attention_vectors = attention_vectors.expand(batachlen, 3, 8, 21, x.shape[-1])
        fea_v = (feas * attention_vectors).sum(dim=1)
        return fea_v


def create_wavelet_filter(wave, in_size, out_size, type=torch.float):
    w = pywt.Wavelet(wave)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=type)
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=type)
    dec_filters = torch.stack([dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)], dim=0)

    dec_filters = dec_filters[:, None].repeat(in_size, 1, 1, 1)

    rec_hi = torch.tensor(w.rec_hi[::-1], dtype=type).flip(dims=[0])
    rec_lo = torch.tensor(w.rec_lo[::-1], dtype=type).flip(dims=[0])
    rec_filters = torch.stack([rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1)], dim=0)

    rec_filters = rec_filters[:, None].repeat(out_size, 1, 1, 1)

    return dec_filters, rec_filters


def wavelet_transform(x, filters):
    b, c, h, w = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = F.conv2d(x, filters, stride=2, groups=c, padding=pad)
    x = x.reshape(b, c, 4, h // 2, w // 2)
    return x


def inverse_wavelet_transform(x, filters):
    b, c, _, h_half, w_half = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = x.reshape(b, c * 4, h_half, w_half)
    x = F.conv_transpose2d(x, filters, stride=2, groups=c, padding=pad)
    return x


# Wavelet Transform Conv(WTConv2d)
class WTConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, bias=True, wt_levels=1, wt_type='db1'):
        super(WTConv2d, self).__init__()

        assert in_channels == out_channels

        self.in_channels = in_channels
        self.wt_levels = wt_levels
        self.stride = stride
        self.dilation = 1

        self.wt_filter, self.iwt_filter = create_wavelet_filter(wt_type, in_channels, in_channels, torch.float)
        self.wt_filter = nn.Parameter(self.wt_filter, requires_grad=False)
        self.iwt_filter = nn.Parameter(self.iwt_filter, requires_grad=False)

        self.wt_function = partial(wavelet_transform, filters=self.wt_filter)
        self.iwt_function = partial(inverse_wavelet_transform, filters=self.iwt_filter)

        self.base_conv = nn.Conv2d(in_channels, in_channels, kernel_size, padding='same', stride=1, dilation=1,
                                   groups=in_channels, bias=bias)
        self.base_scale = _ScaleModule([1, in_channels, 1, 1])

        self.wavelet_convs = nn.ModuleList(
            [nn.Conv2d(in_channels * 4, in_channels * 4, kernel_size, padding='same', stride=1, dilation=1,
                       groups=in_channels * 4, bias=False) for _ in range(self.wt_levels)]
        )
        self.wavelet_scale = nn.ModuleList(
            [_ScaleModule([1, in_channels * 4, 1, 1], init_scale=0.1) for _ in range(self.wt_levels)]
        )

        if self.stride > 1:
            self.stride_filter = nn.Parameter(torch.ones(in_channels, 1, 1, 1), requires_grad=False)
            self.do_stride = lambda x_in: F.conv2d(x_in, self.stride_filter, bias=None, stride=self.stride,
                                                   groups=in_channels)
        else:
            self.do_stride = None

    def forward(self, x):

        x_ll_in_levels = []
        x_h_in_levels = []
        shapes_in_levels = []

        curr_x_ll = x

        for i in range(self.wt_levels):
            curr_shape = curr_x_ll.shape
            shapes_in_levels.append(curr_shape)
            if (curr_shape[2] % 2 > 0) or (curr_shape[3] % 2 > 0):
                curr_pads = (0, curr_shape[3] % 2, 0, curr_shape[2] % 2)
                curr_x_ll = F.pad(curr_x_ll, curr_pads)

            curr_x = self.wt_function(curr_x_ll)
            curr_x_ll = curr_x[:, :, 0, :, :]

            shape_x = curr_x.shape
            curr_x_tag = curr_x.reshape(shape_x[0], shape_x[1] * 4, shape_x[3], shape_x[4])
            curr_x_tag = self.wavelet_scale[i](self.wavelet_convs[i](curr_x_tag))
            curr_x_tag = curr_x_tag.reshape(shape_x)

            x_ll_in_levels.append(curr_x_tag[:, :, 0, :, :])
            x_h_in_levels.append(curr_x_tag[:, :, 1:4, :, :])

        next_x_ll = 0

        for i in range(self.wt_levels - 1, -1, -1):
            curr_x_ll = x_ll_in_levels.pop()
            curr_x_h = x_h_in_levels.pop()
            curr_shape = shapes_in_levels.pop()

            curr_x_ll = curr_x_ll + next_x_ll

            curr_x = torch.cat([curr_x_ll.unsqueeze(2), curr_x_h], dim=2)
            next_x_ll = self.iwt_function(curr_x)

            next_x_ll = next_x_ll[:, :, :curr_shape[2], :curr_shape[3]]

        x_tag = next_x_ll
        assert len(x_ll_in_levels) == 0

        x = self.base_scale(self.base_conv(x))
        x = x + x_tag

        if self.do_stride is not None:
            x = self.do_stride(x)

        return x


class _ScaleModule(nn.Module):
    def __init__(self, dims, init_scale=1.0, init_bias=0):
        super(_ScaleModule, self).__init__()
        self.dims = dims
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)
        self.bias = None

    def forward(self, x):
        return torch.mul(self.weight, x)


class DepthwiseSeparableConvWithWTConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(DepthwiseSeparableConvWithWTConv2d, self).__init__()

        # 深度卷积：使用 WTConv2d 替换 3x3 卷积
        self.depthwise = WTConv2d(in_channels, in_channels, kernel_size=kernel_size)

        # 逐点卷积：使用 1x1 卷积
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x



class WeightSum(nn.Module):
    def __init__(self):
        super(WeightSum, self).__init__()
        self.weight = torch.nn.Parameter(torch.randn(5,))
        self.reset_parameters()
        nn.init.constant_(self.weight, 0.2)

    def reset_parameters(self):
        self.weight.data /= torch.max(torch.abs(self.weight.data))

    def forward(self, x):
        y = x * self.weight.unsqueeze(0).unsqueeze(-1)
        y = torch.sum(y, dim=1)
        return y


class CNN2(nn.Module):
    def __init__(self, Kernel_Size):
        super(CNN2, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=(1, Kernel_Size), bias=False)
        self.conv1_1 = nn.Conv2d(in_channels=8, out_channels=8, kernel_size=(3, 3), bias=False, padding='same')
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=8, kernel_size=(21, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(8)
        self.av2 = nn.AvgPool2d(kernel_size=(1, 10))
        self.dr2 = nn.Dropout(p=0.5)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8*((170 - Kernel_Size + 1)//10), 5)

    def forward(self, x):
        x = torch.reshape(x, (len(x), 1, 21, 170))
        x = self.conv1(x)
        x = self.conv1_1(x)
        x = self.conv2(x)
        x = torch.square(x)
        x = self.bn2(x)
        x = self.av2(x)
        x = self.dr2(x)
        x = self.flatten(x)
        y = self.fc(x)
        return y


class CNN3(nn.Module):
    def __init__(self, Kernel_Size):
        super(CNN3, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=(1, Kernel_Size), bias=False)
        self.cak = CSKConv(in_channels=8, out_channels=8, stride=1, M=3)
        self.senet1 = SELayer(channel=8)
        self.conv1_1 = nn.Conv2d(in_channels=8, out_channels=8, kernel_size=(3, 3), bias=False, padding='same')
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=8, kernel_size=(21, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(8)
        self.av2 = nn.AvgPool2d(kernel_size=(1, 10))
        self.dr2 = nn.Dropout(p=0.5)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8*((170 - Kernel_Size + 1)//10), 5)

    def forward(self, x):
        x = torch.reshape(x, (len(x), 1, 21, 170))
        x = self.conv1(x)
        x = self.cak(x)
        x = self.senet1(x)
        x = self.conv1_1(x)
        x = self.senet1(x)
        x = self.conv2(x)
        x = torch.square(x)
        x = self.bn2(x)
        x = self.av2(x)
        x = self.dr2(x)
        x = self.flatten(x)
        y = self.fc(x)
        return y


class MBKCNN(nn.Module):
    def __init__(self):
        super(MBKCNN, self).__init__()

        self.branch1 = CNN2(100)

        self.branch2 = CNN2(50)

        self.branch3 = CNN2(25)

        self.branch4 = CNN3(100)

        self.branch5 = CNN3(50)

        self.branch6 = CNN3(25)

        self.wtconv = DepthwiseSeparableConvWithWTConv2d(in_channels=1, out_channels=1)

        self.weightsum = WeightSum()
        
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x1 = self.bfilter(x, 0.5, 4).cuda().to(torch.float32)
        x1 = self.branch1(x1)

        x2 = self.bfilter(x, 2, 10).cuda().to(torch.float32)
        x2 = self.branch2(x2)

        x3 = self.bfilter(x, 6, 22).cuda().to(torch.float32)
        x3 = self.branch3(x3)

        x4 = torch.reshape(x, (len(x), 1, 21, 170))
        x4 = self.wtconv(x4)
        x4 = self.branch5(x4)

        x5 = torch.reshape(x, (len(x), 1, 21, 170))
        x5 = self.branch4(x5)

        y = torch.cat([x1.unsqueeze(1), x2.unsqueeze(1), x3.unsqueeze(1), x4.unsqueeze(1), x5.unsqueeze(1)], dim=1)
        y = self.weightsum(y)
        output = self.softmax(y)
        outputb1 = self.softmax(x1)
        outputb2 = self.softmax(x2)
        outputb3 = self.softmax(x3)
        outputb4 = self.softmax(x4)
        outputb5 = self.softmax(x5)

        out = torch.cat([output.unsqueeze(1), outputb1.unsqueeze(1), outputb2.unsqueeze(1), outputb3.unsqueeze(1), outputb4.unsqueeze(1), outputb5.unsqueeze(1)], dim=1)

        return out

    def bfilter(self, x, lowcut, highcut):
        samplerate = 200
        order = 4
        low = lowcut / (samplerate / 2)
        high = highcut / (samplerate / 2)
        b, a = signal.butter(order, [low, high], 'bandpass')
        x = x.cpu().numpy()
        y = signal.filtfilt(b, a, x, axis=2)
        y = torch.from_numpy(y.copy())
        return y



# -------------------------------------------Building-Model-end---------------------------------------------- #


# -------------------------------------------Building-Dataset-start------------------------------------------ #

class EEGData(Dataset):

    def __init__(self, x_data, x_label):
        self.len = len(x_data)
        self.data = torch.from_numpy(x_data)
        self.label = torch.from_numpy(x_label)

    def __getitem__(self, index):
        return self.data[index], self.label[index]

    def __len__(self):
        return self.len

# -------------------------------------------Building-Dataset-end------------------------------------------- #


# ---------------------------------------Defining training method-start-------------------------------------- #

def train_model(model, criterion, optimizer , train_data_loader, valid_data_loader, epoch_num, batch_size, train_name):
    Train_loss = []
    Valid_loss = []
    Train_acc = []
    Valid_acc = []
    # max_acc = -1
    for epoch in range(epoch_num):
        print('---------------------Training(epoch: %d )----------------------' % (epoch + 1))
        t_s = time.time()
        model.train()
        acc, num = 0, 0
        running_loss = 0
        for idx, (data_x, data_y) in enumerate(train_data_loader, 0):
            inputs = Variable(data_x).cuda()
            labels = Variable(data_y).cuda()
            if len(labels) < batch_size:
                labels = labels.view(len(labels))
            else:
                labels = labels.view(batch_size)
            labels = labels.type(torch.cuda.LongTensor)
            optimizer.zero_grad()
            inputs = inputs.type(torch.cuda.FloatTensor)
            outputs = model(inputs).cuda()
            output = outputs[:, 0, :]
            loss = 0.9*criterion(output, labels).cuda() + \
                   0.1*criterion(outputs[:,1,:], labels).cuda() + \
                   0.1*criterion(outputs[:,2,:], labels).cuda() + \
                   0.1*criterion(outputs[:,3,:], labels).cuda() + \
                   0.1*criterion(outputs[:,4,:], labels).cuda() + \
                   0.1*criterion(outputs[:,5,:], labels).cuda() 
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            acc += sum(output.max(axis=1)[1] == labels).cpu()
            num += len(labels)
        train_epoch_loss = running_loss/len(train_data_loader)
        train_acc = 100*acc/num
        Train_acc.append(train_acc.item())
        Train_loss.append(train_epoch_loss)
        print('Train acc: %.2f , Train loss: %.4f' % (train_acc, train_epoch_loss))
        with torch.no_grad():
            model.eval()
            acc, num = 0, 0
            running_loss = 0
            for idx, (data_x, data_y) in enumerate(valid_data_loader, 0):
                inputs = Variable(data_x).cuda()
                labels = Variable(data_y).cuda()
                labels = labels.view(len(labels))
                labels = labels.type(torch.cuda.LongTensor)
                inputs = inputs.type(torch.cuda.FloatTensor)
                outputs = model(inputs).cuda()
                output = outputs[:, 0, :]
                loss = 0.9 * criterion(output, labels).cuda() + \
                       0.1 * criterion(outputs[:, 1, :], labels).cuda() + \
                       0.1 * criterion(outputs[:, 2, :], labels).cuda() + \
                       0.1 * criterion(outputs[:, 3, :], labels).cuda() + \
                       0.1 * criterion(outputs[:, 4, :], labels).cuda() + \
                       0.1 * criterion(outputs[:, 5, :], labels).cuda() 
                running_loss += loss.item()
                acc += sum(output.max(axis=1)[1] == labels).cpu()
                num += len(labels)
            valid_epoch_loss = running_loss / len(valid_data_loader)
            valid_acc = 100 * acc / num
            Valid_acc.append(valid_acc.item())
            Valid_loss.append(valid_epoch_loss)
            print('Valid acc: %.2f , Valid loss: %.4f' % (valid_acc, valid_epoch_loss))
            # if valid_acc > max_acc:
            #     max_acc = valid_acc
            #     torch.save(model.state_dict(), './Model/' + train_name + '_model.pth')


        t_e = time.time()
        print('Time: %.2f ms per epoch' % ((t_e - t_s)*1000))


    w = open('./Epoch_loss/' + train_name + '.txt', 'w')
    w.write(str(Train_loss))
    w.write('\n')
    w.write(str(Valid_loss))
    w.write('\n')
    w.write(str(Train_acc))
    w.write('\n')
    w.write(str(Valid_acc))
    w.close()
    
    torch.save(model.state_dict(), './Model/' + train_name + '_model.pth')


# ---------------------------------------Defining training method-end-------------------------------------- #


# ---------------------------------------Defining testing method-start----------------------------------- #
def test_model(model, train_name, test_data_loader):
    model.load_state_dict(torch.load('./Model/' + train_name + '_model.pth'))
    model.eval()
    acc, num = 0, 0
    with torch.no_grad():
        for index, (test_data, test_label) in enumerate(test_data_loader, 0):
            inputs = Variable(test_data).cuda()
            labels = Variable(test_label).cuda()
            labels = labels.view(len(labels))
            labels = labels.type(torch.cuda.LongTensor)
            inputs = inputs.type(torch.cuda.FloatTensor)
            outputs = model(inputs).cuda()
            output = outputs[:, 0, :]
            _, predicted = torch.max(output.data, 1)
            for item in range(len(labels)):
                num += 1
                if predicted[item] == labels[item]:
                    acc += 1
    print('The test accuracy of ' + train_name + ' is:  %.4f' % (100*acc/num))
    return 100*acc/num
# ---------------------------------------Defining testing method-end------------------------------------- #


# ---------------------------------------Make dir------------------------------------- #
def mkdir(path):
    folder = os.path.exists(path)

    if not folder:  # 判断是否存在文件夹如果不存在则创建为文件夹
        os.makedirs(path)  # makedirs 创建文件时如果路径不存在会创建这个路径

# -------------------------------------End make dir----------------------------------- #



# -------------------------------------------Read-RawData-start-------------------------------------------- #

#路径要改
mkdir('/home/huyb/code/Model')
mkdir('/home/huyb/code/Epoch_loss')

file_path = '/home/huyb/dataSet/RawData'
files = os.listdir(file_path)
File_list = []
Subject_list = []
s = 1

myDict = {'A' : 1, 'B' : 1, 'C' : 1, 'D' : 1, 'E' : 1, 'F' : 1, 'G' : 1, 'H' : 1, 'I' : 1}

for i in range(len(files)):

    File_list.append(file_path + '/' + files[i])
    
    Subject_name = files[i][10]
    Subject_session = myDict[Subject_name]
    myDict[Subject_name] += 1
    Subject_list.append(Subject_name + str(Subject_session))



# -------------------------------------------Read-RawData-end---------------------------------------------- #
All_Subject_acc = []
# -------------------------------------------Preprocessing-start--------------------------------------------- #
for subject in range(len(Subject_list)):
    File = File_list[subject]
    Subject = Subject_list[subject]
    Data = scio.loadmat(File)
    Label = []
# 数据转换为 通道*时间点 的形式，大小为：22*718600
    data = np.transpose(Data['o']['data'][0][0])
    data = data[:21, :]
# 通道转换为 1*21 的大小
    channel = np.transpose(Data['o']['chnames'][0][0])
    ch_n = []
    ch_t = []
    for i in range(channel.shape[1] - 1):
        ch_n.append(channel[0][i][0])
        ch_t.append('eeg')
# 采样率
    sampFreq = Data['o']['sampFreq'][0][0][0][0]
# 事件标签
    marker = np.transpose(Data['o']['marker'][0][0])
    marker = marker[0]
    events = []
    for i in range(1, len(marker)):
        if 5 >= marker[i] >= 1 > marker[i - 1]:
            events.append([i, marker[i-1]-1, marker[i]-1])
            Label.append(marker[i] - 1)
    events = np.array(events)
    Label = np.array(Label)
    event_id = dict(Thumb=0, Index=1, Middle=2, Ring=3, Little=4)
    tmin = 0
    if sampFreq == 1000:
        tmax = 0.85
    else:
        tmax = 0.845

# 制作mne的raw文件
    info = mne.create_info(
        ch_names=ch_n,
        ch_types=ch_t,
        sfreq=sampFreq
    )
    info.set_montage('standard_1020')

    raw = mne.io.RawArray(data, info)

# 平均参考
    raw = raw.set_eeg_reference(ref_channels='average')
# 30 Hz 低通滤波
    raw = raw.filter(0, 30, fir_design='firwin')
# 数据分割
    epochs = mne.Epochs(raw, events, event_id=event_id, tmin=tmin, tmax=tmax, baseline=(0, 0), preload=True)

# 1000 Hz降采样为 200 Hz
    if sampFreq == 1000:
        epochs.resample(200, npad='auto')

    X = epochs.get_data()
    Y = Label
# -------------------------------------------Preprocessing-end---------------------------------------------- #


# -------------------------------------------Splitting dataset-start---------------------------------------  #

# 10 折交叉验证： 90 % 训练，10 % 测试
    Subject_acc = []
    KF = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    fold = 1
    for train_index, test_index in KF.split(X):
        X_train, X_test = X[train_index, :, :], X[test_index, :, :]
        Y_train, Y_test = Y[train_index], Y[test_index]

        Train_set = EEGData(X_train, Y_train)
        Test_set = EEGData(X_test, Y_test)

        Train_set_iter = DataLoader(dataset=Train_set, batch_size=BATCH_SIZE, drop_last=False)
        Test_set_iter = DataLoader(dataset=Test_set, batch_size=BATCH_SIZE, drop_last=False)

# -------------------------------------------Splitting dataset-end------------------------------------------ #

# -----------------------------------------------Running-start---------------------------------------------- #

        model = MBKCNN().cuda()
        criterion = nn.CrossEntropyLoss().cuda()
        
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        train_name = Subject + '_' + str(fold)
        train_model(model, criterion, optimizer, Train_set_iter, Test_set_iter, EPOCHS, BATCH_SIZE, train_name)

        new_model = MBKCNN().cuda()
        Test_acc = test_model(new_model, train_name, Test_set_iter)

        Subject_acc.append(Test_acc)
        fold += 1

    All_Subject_acc.append(Subject_acc)
    Subject_acc = np.array(Subject_acc)
    print('Average classification accuracy of subject ' + Subject + ' : %f ' % (np.mean(Subject_acc)))

# -----------------------------------------------Running-end---------------------------------------------- #
f = open('./Result/Result.txt', 'w')
for i in range(len(All_Subject_acc)):
    result = All_Subject_acc[i]
    f.write(str(result))
    f.write('\n')
f.close()
All_Subject_acc = np.array(All_Subject_acc)

g = open('./Result/Res.txt', 'w')
g.write('                      ' + __file__ + '\n')

print('---------------------Accuracy of each subject--------------------')
for i in range(len(All_Subject_acc)):
    print('                      ' + str(i+1) + ' ' + 'Subject ' + Subject_list[i] + ' : ' +
          str(np.around(np.mean(All_Subject_acc[i]), 4)) + '\n')
    g.write('                      ' + str(i+1) + ' ' + 'Subject ' + Subject_list[i] + ' : ' +
          str(np.around(np.mean(All_Subject_acc[i]), 4)) + '\n')
print('                           ' + 'mean    : ' + str(np.mean(All_Subject_acc)))
g.write('                           ' + 'mean    : ' + str(np.mean(All_Subject_acc)) + '\n')
g.close()
print('-----------------------------------------------------------------')