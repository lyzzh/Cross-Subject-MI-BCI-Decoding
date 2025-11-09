import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torch.autograd as autograd
import itertools
import datetime

# 假设已有的工具函数
from util import Conv2dWithConstraint, LinearWithConstraint
from TCN_util import TemporalConvNet

# 设置路径
current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(current_path)[0]
sys.path.append(current_path)
sys.path.append(rootPath)


# 残差块
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, groups, max_norm=1.):
        super(ResidualBlock, self).__init__()
        self.conv1 = Conv2dWithConstraint(in_channels=in_channels, out_channels=out_channels,
                                          kernel_size=(1, 1), groups=groups, bias=False, max_norm=max_norm)
        self.conv2 = Conv2dWithConstraint(in_channels=out_channels, out_channels=out_channels,
                                          kernel_size=(1, 3), padding='same', groups=groups, bias=False,
                                          max_norm=max_norm)
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        out += self.shortcut(residual)
        return out


# 源域特征提取器
class preEncoder_Sour(nn.Module):
    def __init__(self, FT=32, dropout_rate=0.5):
        super(preEncoder_Sour, self).__init__()
        self.stage1 = nn.Sequential(
            Conv2dWithConstraint(1, FT, kernel_size=(1, 32), padding='same', bias=False),
            nn.BatchNorm2d(FT),
            nn.ELU(),
            Conv2dWithConstraint(FT, FT, kernel_size=(1, 32), padding='same', bias=False),
            nn.BatchNorm2d(FT),
            nn.ELU()



        )
        self.stage2 = nn.Sequential(
            Conv2dWithConstraint(FT, 2 * FT, kernel_size=(3, 1), groups=FT, bias=False, max_norm=1.),
            nn.BatchNorm2d(2 * FT),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8)),
            nn.Dropout(dropout_rate)
        )
        self.res_blocks = nn.Sequential(
            ResidualBlock(2 * FT, 2 * FT, groups=FT),
            ResidualBlock(2 * FT, 2 * FT, groups=FT),
            ResidualBlock(2 * FT, 2 * FT, groups=FT),
            ResidualBlock(2 * FT, 2 * FT, groups=FT)
        )
        self.after_conv_2 = nn.Sequential(
            nn.BatchNorm2d(2 * FT),
            nn.ELU(inplace=True),
            nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8)),
            nn.Dropout(dropout_rate)
        )

    def forward(self, X):
        x, y = X[0], X[1]
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.res_blocks(x)
        x = self.after_conv_2(x)
        x = torch.squeeze(x, dim=2)
        return (x, y)


# 目标域特征提取器
class preEncoder_Targ(nn.Module):
    def __init__(self, FT=32, dropout_rate=0.5):
        super(preEncoder_Targ, self).__init__()
        self.stage1 = nn.Sequential(
            Conv2dWithConstraint(1, FT, kernel_size=(1, 32), padding='same', bias=False),
            nn.BatchNorm2d(FT),
            nn.ELU(),
            Conv2dWithConstraint(FT, FT, kernel_size=(1, 32), padding='same', bias=False),
            nn.BatchNorm2d(FT),
            nn.ELU()
        )
        self.stage2 = nn.Sequential(
            Conv2dWithConstraint(FT, 2 * FT, kernel_size=(3, 1), groups=FT, bias=False, max_norm=1.),
            nn.BatchNorm2d(2 * FT),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8)),
            nn.Dropout(dropout_rate)
        )
        self.res_blocks = nn.Sequential(
            ResidualBlock(2 * FT, 2 * FT, groups=FT),
            ResidualBlock(2 * FT, 2 * FT, groups=FT),
            ResidualBlock(2 * FT, 2 * FT, groups=FT),
            ResidualBlock(2 * FT, 2 * FT, groups=FT)
        )
        self.after_conv_2 = nn.Sequential(
            nn.BatchNorm2d(2 * FT),
            nn.ELU(inplace=True),
            nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8)),
            nn.Dropout(dropout_rate)
        )

    def forward(self, X):
        x, y = X[0], X[1]
        y = self.stage1(y)
        y = self.stage2(y)
        y = self.res_blocks(y)
        y = self.after_conv_2(y)
        y = torch.squeeze(y, dim=2)
        return (x, y)


# 特征提取器
class Feature_Extractor(nn.Module):
    def __init__(self, FT=32, dropout_rate=0.5):
        super(Feature_Extractor, self).__init__()
        self.encoder_sour = preEncoder_Sour(FT, dropout_rate)
        self.encoder_targ = preEncoder_Targ(FT, dropout_rate)

    def forward(self, X):
        sour_feature = self.encoder_sour(X)
        targ_feature = self.encoder_targ(X)
        return (sour_feature[0], targ_feature[1])


# 分类器
class Classifier(nn.Module):
    def __init__(self, in_features=64, n_classes=2, tcn_kernelSize=4, tcn_dropout=0.3):
        super(Classifier, self).__init__()
        self.tcn_block = TemporalConvNet(
            num_inputs=in_features,
            num_channels=[in_features, in_features],
            kernel_size=tcn_kernelSize,
            dropout=tcn_dropout
        )
        self.cls_head = nn.Sequential(
            LinearWithConstraint(in_features, n_classes, max_norm=0.25)
        )

    def forward(self, x):
        x = self.tcn_block(x)
        x = x[:, :, -1]
        return self.cls_head(x)


# 判别器
class Discriminator(nn.Module):
    def __init__(self, in_features=64, time_steps=15, n_classes=2):
        super(Discriminator, self).__init__()
        self.flatten = nn.Flatten()
        self.cls_head = nn.Sequential(
            LinearWithConstraint(in_features * time_steps, n_classes, max_norm=0.25)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.cls_head(x)


# WGAN-GP 梯度惩罚
def compute_gradient_penalty(D, real_samples, fake_samples):
    alpha = torch.tensor(np.random.random((real_samples.size(0), 1, 1)), dtype=torch.float32, device='cuda')
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = D(interpolates)
    fake = Variable(torch.ones(d_interpolates.shape, device='cuda'), requires_grad=False)
    gradients = autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty


# 权重初始化
def weights_init_normal(m):
    if isinstance(m, nn.Conv2d):
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)


# 主类
class DATrans:
    def __init__(self, nsub):
        self.batch_size = 64
        self.n_epochs = 1000
        self.c_dim = 2
        self.lr = 0.0002
        self.b1 = 0.5
        self.b2 = 0.999
        self.lambda_cen = 1.0
        self.lambda_gp = 10
        self.alpha = 0.0002
        self.nSub = nsub
        self.root = 'D:\\Sencond_work\\2B_npy'

        os.makedirs("2B_RESULT_32_2/results/test", exist_ok=True)
        os.makedirs("2B_RESULT_32_2/model", exist_ok=True)
        self.log_write = open(f"2B_RESULT_32_2/results/test/log_subject{self.nSub}.txt", "w")

        self.Tensor = torch.cuda.FloatTensor
        self.LongTensor = torch.cuda.LongTensor
        self.criterion_l1 = nn.L1Loss().cuda()
        self.criterion_l2 = nn.MSELoss().cuda()
        self.criterion_cls = nn.CrossEntropyLoss().cuda()

        self.Feature_Extractor = Feature_Extractor().cuda()
        self.Classifier = Classifier().cuda()
        self.Discriminator = Discriminator().cuda()

        self.Feature_Extractor = nn.DataParallel(self.Feature_Extractor)
        self.Classifier = nn.DataParallel(self.Classifier)
        self.Discriminator = nn.DataParallel(self.Discriminator)

        self.centers = {}

    def interaug(self, timg, label):
        aug_data = []
        aug_label = []
        for cls4aug in range(2):
            cls_idx = np.where(label == cls4aug + 1)[0]
            tmp_data = timg[cls_idx]
            tmp_label = label[cls_idx]
            tmp_aug_data = np.zeros((int(self.batch_size / 8), 1, 3, 1000))
            for ri in range(int(self.batch_size / 8)):
                for rj in range(8):
                    rand_idx = np.random.randint(0, tmp_data.shape[0], 8)
                    tmp_aug_data[ri, :, :, rj * 125:(rj + 1) * 125] = tmp_data[rand_idx[rj], :, :,
                                                                      rj * 125:(rj + 1) * 125]
            aug_data.append(tmp_aug_data)
            aug_label.append(tmp_label[:int(self.batch_size / 8)])
        aug_data = np.concatenate(aug_data)
        aug_label = np.concatenate(aug_label)
        aug_shuffle = np.random.permutation(len(aug_data))
        aug_data = aug_data[aug_shuffle]
        aug_label = aug_label[aug_shuffle]
        return torch.from_numpy(aug_data).cuda().float(), torch.from_numpy(aug_label - 1).cuda().long()

    def get_data(self):
        source_data, source_label = [], []
        for sub_index in range(1, 10):
            if sub_index != self.nSub:
                tmp_one_sub_data = np.load(os.path.join(self.root, f'B0{sub_index}T.npy'))
                tmp_one_sub_label = np.load(os.path.join(self.root, f'B0{sub_index}T_labels.npy'))
                source_data.append(tmp_one_sub_data)
                source_label.append(tmp_one_sub_label)
        self.source_data = np.concatenate(source_data)  # (3280, 1, 3, 1000)
        self.source_label = np.concatenate(source_label)  # (3280,)

        self.train_data = np.load(os.path.join(self.root, f'B0{self.nSub}T.npy'))  # (400, 1, 3, 1000)
        self.train_label = np.load(os.path.join(self.root, f'B0{self.nSub}T_labels.npy'))  # (400,)
        self.target_data = self.train_data
        self.target_label = self.train_label

        # 动态对齐样本数
        target_samples = len(self.train_data)  # 400
        full_samples = target_samples * 8  # 3200
        source_samples = len(self.source_data)  # 3280
        if source_samples > full_samples:
            self.source_data = self.source_data[:full_samples]
            self.source_label = self.source_label[:full_samples]
        elif source_samples < full_samples:
            repeat_times = (full_samples // source_samples) + 1
            self.source_data = np.concatenate([self.source_data] * repeat_times)[:full_samples]
            self.source_label = np.concatenate([self.source_label] * repeat_times)[:full_samples]

        shuffle_num = np.random.permutation(len(self.source_data))
        self.source_data = self.source_data[shuffle_num]
        self.source_label = self.source_label[shuffle_num]

        self.full_data = np.concatenate([self.target_data] * 8)  # (3200, 1, 3, 1000)
        self.full_label = np.concatenate([self.target_label] * 8)  # (3200,)

        self.test_data = np.load(os.path.join(self.root, f'B0{self.nSub}E.npy'))  # (320, 1, 3, 1000)
        self.test_label = np.load(os.path.join(self.root, f'B0{self.nSub}E_labels.npy'))  # (320,)

        return self.source_data, self.source_label, self.full_data, self.full_label, self.test_data, self.test_label

    def update_centers(self, feature, label):
        deltac = {}
        count = {}
        for i, l in enumerate(label):
            if l in deltac:
                deltac[l] += self.centers[l] - feature[i]
                count[l] += 1
            else:
                deltac[l] = self.centers[l] - feature[i]
                count[l] = 1
        for ke in deltac.keys():
            deltac[ke] = deltac[ke] / (count[ke] + 1)
        return deltac

    def train(self):
        self.Feature_Extractor.apply(weights_init_normal)
        self.Classifier.apply(weights_init_normal)
        self.Discriminator.apply(weights_init_normal)

        sour_img, sour_label, img, label, test_data, test_label = self.get_data()
        print(f"sour_img shape: {sour_img.shape}, sour_label shape: {sour_label.shape}")
        print(f"img shape: {img.shape}, label shape: {label.shape}")
        print(f"test_data shape: {test_data.shape}, test_label shape: {test_label.shape}")
        sour_img = torch.from_numpy(sour_img).float()
        sour_label = torch.from_numpy(sour_label - 1).long()
        img = torch.from_numpy(img).float()
        label = torch.from_numpy(label - 1).long()

        dataset = torch.utils.data.TensorDataset(img, label, sour_img, sour_label)
        self.dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        test_data = torch.from_numpy(test_data).float()
        test_label = torch.from_numpy(test_label - 1).long()
        test_dataset = torch.utils.data.TensorDataset(test_data, test_label)
        self.test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=self.batch_size, shuffle=True)

        for i in range(self.c_dim):
            self.centers[i] = torch.randn(64, 15).cuda()

        optimizer = torch.optim.Adam(itertools.chain(self.Feature_Extractor.parameters(), self.Classifier.parameters()),
                                     lr=self.lr, betas=(self.b1, self.b2))
        optimizer_dis = torch.optim.Adam(self.Discriminator.parameters(), lr=self.lr, betas=(self.b1, self.b2))

        bestAcc, averAcc, num = 0, 0, 0
        for e in range(self.n_epochs):
            tacc, tnum = 0, 0
            self.Feature_Extractor.train()
            self.Classifier.train()
            self.Discriminator.train()

            for i, (img, label, sour_img, sour_label) in enumerate(self.dataloader):
                img = Variable(img.type(self.Tensor))
                label = Variable(label.type(self.LongTensor))
                sour_img = Variable(sour_img.type(self.Tensor))
                sour_label = Variable(sour_label.type(self.LongTensor))

                if (i + 1) % 1 == 0:
                    optimizer_dis.zero_grad()
                    sour_feature, feature = self.Feature_Extractor((sour_img, img))
                    pre_dom = self.Discriminator(feature.detach())
                    pre_dom_sour = self.Discriminator(sour_feature.detach())
                    gradient_penalty = compute_gradient_penalty(self.Discriminator, feature, sour_feature)
                    loss_D = -torch.mean(pre_dom) + torch.mean(pre_dom_sour) + self.lambda_gp * gradient_penalty
                    loss_D.backward()
                    optimizer_dis.step()

                if (i + 1) % 1 == 0:
                    optimizer.zero_grad()
                    aug_data, aug_label = self.interaug(self.target_data, self.target_label)
                    img = torch.cat((img[:32], aug_data))
                    label = torch.cat((label[:32], aug_label))
                    sour_feature, feature = self.Feature_Extractor((sour_img, img))
                    out_cls = self.Classifier(feature)
                    sour_out_cls = self.Classifier(sour_feature)
                    pre_cls_fake = self.Discriminator(sour_feature)

                    loss_cls_targ = self.criterion_cls(out_cls, label)
                    loss_cls_sour = self.criterion_cls(sour_out_cls, sour_label)
                    loss_Joint_cls = loss_cls_targ + loss_cls_sour

                    for tk in range(len(label)):
                        tnum += 1
                        train_pred = torch.max(out_cls, 1)[1]
                        if train_pred[tk] == label[tk]:
                            tacc += 1

                    loss_Joint_adv = -torch.mean(pre_cls_fake)
                    cen_feature_st = torch.cat((feature, sour_feature), dim=0)
                    cen_label_st = torch.cat((label, sour_label))
                    loss_Cen = sum(self.criterion_l2(self.centers[la], cen_feature_st[k])
                                   for k, la in enumerate(cen_label_st.cpu().numpy()))

                    loss_U = loss_Joint_cls + loss_Joint_adv + self.lambda_cen / 5 * loss_Cen
                    loss_U.backward()
                    optimizer.step()

                    deltacA = self.update_centers(feature, label.cpu().numpy())
                    with torch.no_grad():
                        for ke in deltacA.keys():
                            self.centers[ke] -= self.alpha * deltacA[ke]

                torch.save(self.Feature_Extractor.state_dict(), f"2B_RESULT_32_2/model/sub{self.nSub}_Enc.pth")
                torch.save(self.Classifier.state_dict(), f"2B_RESULT_32_2/model/sub{self.nSub}_Cls.pth")
                torch.save(self.Discriminator.state_dict(), f"2B_RESULT_32_2/model/sub{self.nSub}_Dis.pth")

            tacc = 1.0 * tacc / tnum
            if (e + 1) % 1 == 0:
                acc = self.test(e)
                num += 1
                averAcc += acc
                if acc > bestAcc:
                    bestAcc = acc

            print(f'Epoch: {e}  Loss_D: {loss_D:.4f}  Loss_U: {loss_U:.4f}  Train_acc: {tacc:.5f}  Test_acc: {acc:.5f}')
            self.log_write.write(f'Epoch: {e}  Loss_D: {loss_D:.4f}  Loss_U: {loss_U:.4f}  Train_acc: {tacc:.5f}\n')

        averAcc /= num
        print(f'Average accuracy: {averAcc}, Best accuracy: {bestAcc}')
        self.log_write.write(f'Average accuracy: {averAcc}\nBest accuracy: {bestAcc}\n')
        self.log_write.close()
        return bestAcc, averAcc

    def test(self, e):
        feature_extractor = Feature_Extractor().cuda()
        classifier = Classifier().cuda()
        feature_extractor = nn.DataParallel(feature_extractor)
        classifier = nn.DataParallel(classifier)
        feature_extractor.load_state_dict(torch.load(f"2B_RESULT_32_2/model/sub{self.nSub}_Enc.pth", weights_only=True))
        classifier.load_state_dict(torch.load(f"2B_RESULT_32_2/model/sub{self.nSub}_Cls.pth", weights_only=True))

        acc, num_samples = 0, 0
        feature_extractor.eval()
        classifier.eval()
        for test_data, test_label in self.test_dataloader:
            test_data = Variable(test_data.type(self.Tensor))
            test_label = Variable(test_label.type(self.LongTensor))
            _, feature = feature_extractor((test_data, test_data))
            Cls = classifier(feature)
            y_pred = torch.max(Cls, 1)[1]
            acc += (y_pred == test_label).sum().item()
            num_samples += len(test_label)
        acc = acc / num_samples
        self.log_write.write(f"{e}    {acc}\n")
        return acc


def main():
    os.makedirs("2B_RESULT_32_2/results/test", exist_ok=True)
    os.makedirs("2B_RESULT_32_2/model", exist_ok=True)
    result_write = open("2B_RESULT_32_2/results/test/sub_result.txt", "w")
    best, aver = 0, 0
    for i in range(1, 10):
        starttime = datetime.datetime.now()
        datrans = DATrans(i)
        bestAcc, averAcc = datrans.train()
        result_write.write(f'Subject {i}: Best accuracy: {bestAcc}\n')
        result_write.write(f'Subject {i}: Average accuracy: {averAcc}\n')
        best += bestAcc
        aver += averAcc
        print(f'Subject {i} duration: {datetime.datetime.now() - starttime}')
    best /= 9
    aver /= 9
    result_write.write(f'Average Best accuracy: {best}\n')
    result_write.write(f'Average Aver accuracy: {aver}\n')
    result_write.close()


if __name__ == "__main__":
    main()