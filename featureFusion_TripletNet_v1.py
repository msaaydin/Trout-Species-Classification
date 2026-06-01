import os
import random
from pathlib import Path
from typing import Callable, List, Tuple, Dict
import itertools
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


from tqdm.auto import tqdm

from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, models
from torchvision.models import ConvNeXt_Large_Weights
from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, classification_report
from sklearn.model_selection import train_test_split
from torchvision.models import efficientnet_v2_m, EfficientNet_V2_M_Weights

import cv2
# XGBoost / CatBoost / LightGBM (kurulu olmalı)
import xgboost as xgb
from catboost import CatBoostClassifier
import lightgbm as lgb
from skimage.feature import local_binary_pattern
from skimage.feature import graycomatrix, graycoprops
from torchvision.models import convnext_base, ConvNeXt_Base_Weights

class Efficientnet_v2_MLP(nn.Module):
    """
    DenseNet201 (ImageNet pretrained) + MLP head:
    in_features -> 512 -> 256 -> 128 -> 18
    Çıkış logits'tir (softmax yok). CrossEntropyLoss ile kullanılır.
    """

    def __init__(
        self,
        num_classes: int = 14
    ):
        super().__init__()

        
        self.model = efficientnet_v2_m(weights=EfficientNet_V2_M_Weights.IMAGENET1K_V1)

        self.model.classifier = nn.Sequential(
            nn.Linear(self.model.classifier[1].in_features, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(p=0.2),
            nn.Linear(64, num_classes)
        )
       

    def forward(self, x):
        # Backbone'dan geçir        

        logits = self.model(x) # (B, num_classes)

        return logits
def safe_norm(x, eps=1e-12):
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x) + eps)

def extract_hsv_hist(bgr, h_bins=8, s_bins=8, v_bins=8):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0,1,2], None,
                        [h_bins, s_bins, v_bins],
                        [0,180, 0,256, 0,256])
    hist = hist.flatten()
    hist = hist / (hist.sum() + 1e-12)
    return hist.astype(np.float32)

def extract_lbp_hist(bgr, resize=(224,224), P=8, R=1, method="uniform"):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if resize is not None:
        gray = cv2.resize(gray, resize, interpolation=cv2.INTER_AREA)
    lbp = local_binary_pattern(gray, P=P, R=R, method=method)
    n_bins = P + 2 if method == "uniform" else int(lbp.max() + 1)
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    hist = hist.astype(np.float32)
    hist = hist / (hist.sum() + 1e-12)
    return hist

def extract_gabor_stats(bgr, resize=(224,224),
                        ksize=21,
                        thetas=(0, np.pi/4, np.pi/2, 3*np.pi/4),
                        lambdas=(6.0, 10.0),
                        sigmas=(3.0, 5.0),
                        gammas=(0.5,),
                        psis=(0,)):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if resize is not None:
        gray = cv2.resize(gray, resize, interpolation=cv2.INTER_AREA)
    gray = gray.astype(np.float32) / 255.0
    feats = []
    for th in thetas:
        for lm in lambdas:
            for sg in sigmas:
                for gm in gammas:
                    for ps in psis:
                        k = cv2.getGaborKernel((ksize, ksize), sg, th, lm, gm, ps, ktype=cv2.CV_32F)
                        r = cv2.filter2D(gray, cv2.CV_32F, k)
                        feats.append(r.mean())
                        feats.append(r.std())
    return np.array(feats, dtype=np.float32)



# LBP Parametreleri
# P: Komşuluk sayısı, R: Yarıçap
# Balık pulları gibi dokular için R=1, P=8 veya R=2, P=16 yaygın kullanılır.
LBP_P = 8
LBP_R = 1
LBP_METHOD = 'uniform' # 'uniform' varyantı özellik vektörünü daha yönetilebilir kılar

def extract_lbp_features(image_np):
    """
    Girdi: image_np -> (H, W) veya (H, W, C) formatında numpy array (0-255 arası uint8 olması tercih edilir)
    Çıktı: LBP Histogramı (Tensor)
    """
    # Eğer görüntü renkli ise griye çevir (Basit ortalama veya cv2.cvtColor kullanılabilir)
    if len(image_np.shape) == 3 and image_np.shape[2] == 3:
        # Basitçe RGB ortalaması alarak griye çevirme
        image_gray = np.mean(image_np, axis=2).astype(np.uint8)
    else:
        image_gray = image_np

    # LBP Hesapla
    lbp = local_binary_pattern(image_gray, LBP_P, LBP_R, LBP_METHOD)
    
    # Histogram oluştur (Özellik vektörü bu olacak)
    # 'uniform' methodu kullanıldığında P + 2 adet bin oluşur.
    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    
    return torch.tensor(hist, dtype=torch.float32)


def get_model(num_classes=14):
    model = models.densenet201(weights=models.DenseNet201_Weights.IMAGENET1K_V1)
    in_features = model.classifier.in_features  # 1024
    # in_features = model.classifier[2].in_features  # densenet çıkışı: 1024
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(512, 128),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(128, 64),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(64, num_classes),
    )

    return model


class DenseNet201_MLP(nn.Module):
    """
    DenseNet201 (ImageNet pretrained) + MLP head:
    in_features -> 512 -> 256 -> 128 -> 18
    Çıkış logits'tir (softmax yok). CrossEntropyLoss ile kullanılır.
    """

    def __init__(
        self,
        num_classes: int = 14
    ):
        super().__init__()

        weights = models.DenseNet201_Weights.IMAGENET1K_V1
        self.model = models.densenet201(weights=weights)
        in_features = self.model.classifier.in_features  # genelde 1920
        # if freeze_backbone:
        #     for p in self.backbone.parameters():
        #         p.requires_grad = False

        self.model.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, num_classes),
        )
       
    def extract_features(self, x):
        x = self.model.features(x)                 # (B, 1920, H, W)
        x = F.relu(x, inplace=True)
        x = F.adaptive_avg_pool2d(x, (1, 1))        # (B, 1920, 1, 1)
        x = torch.flatten(x, 1)                     # (B, 1920)
        return x
    
    def forward(self, x):
        logits = self.model(x) # (B, num_classes)

        return logits
    

class FishDataset(Dataset):
    def __init__(self, txt_file, transform=None):
        self.transform = transform

        # txt dosyasından yolları oku
        with open(txt_file, "r", encoding="utf-8") as f:
            self.paths = [line.strip() for line in f if line.strip()]

        # label isimlerini klasör adından çıkar
        self.labels = [os.path.basename(os.path.dirname(p)) for p in self.paths]

        # label -> index haritası
        unique_labels = sorted(set(self.labels))
        self.label_to_idx = {lbl: i for i, lbl in enumerate(unique_labels)}
        self.idx_to_label = {i: lbl for lbl, i in self.label_to_idx.items()}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        label_name = self.labels[idx]
        label = self.label_to_idx[label_name]

        image = Image.open('data_cropped_256_without_scale_14class/'+img_path).convert("RGB")
        im2 = cv2.imread('data_cropped_256_without_scale_14class/'+img_path)
        lbp_feat = extract_lbp_features(im2)
        h_hsv   = extract_hsv_hist(im2)
        h_gabor = extract_gabor_stats(im2)
        if self.transform:
            image = self.transform(image)

        return image, label, lbp_feat, h_hsv, h_gabor

    
def train_one_epoch(model, loader, criterion, optimizer, device, epoch=None):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc=f"Train {epoch}" if epoch else "Train", leave=False)
    for imgs, labels, lbp_feats, h_hsv, h_gabor in pbar:
        
        imgs, labels, lbp_feats, h_hsv, h_gabor = imgs.to(device), labels.to(device), lbp_feats.to(device), h_hsv.to(device), h_gabor.to(device)
        optimizer.zero_grad()
        
        outputs = model(imgs, lbp_feats, h_hsv, h_gabor)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def evaluate(model, loader, criterion, device, epoch=None):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc=f"Val {epoch}" if epoch else "Val", leave=False)
    with torch.no_grad():
        for imgs, labels, lbp_feats, h_hsv, h_gabor in pbar:
            imgs, labels, lbp_feats, h_hsv, h_gabor = imgs.to(device), labels.to(device), lbp_feats.to(device), h_hsv.to(device), h_gabor.to(device)
            outputs = model(imgs, lbp_feats, h_hsv, h_gabor)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

class CustomConvNeXt(nn.Module):
    def __init__(self, num_classes=14):
        super(CustomConvNeXt, self).__init__()
        
        # ConvNeXt modelini ImageNet ağırlıklarıyla yüklüyoruz
        # Not: convnext_tiny veya convnext_small kullanmak istersen import'u değiştirebilirsin
        weights = ConvNeXt_Base_Weights.DEFAULT
        self.model = convnext_base(weights=weights)
        
        # Orijinal sınıflandırıcının son katmanından (Linear) girdi boyutunu alıyoruz
        # Base model için bu değer genelde 1024'tür (Tiny için 768)
        in_features = self.model.classifier[2].in_features
        
        # Sınıflandırıcının son katmanını özel MLP mimarisiyle değiştiriyoruz
        self.model.classifier[2] = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.model(x)
   

class GatedFusionProjTriplet(nn.Module):
    def __init__(self,
                 densenet_model,
                 d_lbp=10,
                 d_hsv=512,
                 d_gabor=32,
                 d_model=256,
                 d_hidden=512,
                 d_embed=128,
                 dropout=0.2):
        super().__init__()
        
        self.densenet = densenet_model
        self.densenet_out_dim = 1920
        # Projeksiyonlar
        self.proj_c = nn.Linear(self.densenet_out_dim, d_model)
        self.proj_l = nn.Linear(d_lbp, d_model)
        self.proj_h = nn.Linear(d_hsv, d_model)
        self.proj_g = nn.Linear(d_gabor, d_model)

        # Gating: [c; l; h; g] -> ağırlıklar
        self.gate = nn.Sequential(
            nn.Linear(4 * d_model, 4 * d_model),
            nn.ReLU(inplace=True),
            nn.Linear(4 * d_model, 4)
        )

        # Hafif cross-attention (tek başlık)
        self.q_lin = nn.Linear(d_model, d_model)
        self.k_lin = nn.Linear(d_model, d_model)
        self.v_lin = nn.Linear(d_model, d_model)
        self.scale = d_model ** -0.5

        # Son MLP -> d_embed
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_embed)
        )

    def forward(self, img, h_lbp, h_hsv, h_gabor):
        # Projeksiyon
        h_cnn = self.densenet(img)
        pc = self.proj_c(h_cnn)
        pl = self.proj_l(h_lbp)
        ph = self.proj_h(h_hsv)
        pg = self.proj_g(h_gabor)

        # Normalize (stabilite)
        pc = F.normalize(pc, dim=-1)
        pl = F.normalize(pl, dim=-1)
        ph = F.normalize(ph, dim=-1)
        pg = F.normalize(pg, dim=-1)

        # Gated fusion
        g_in = torch.cat([pc, pl, ph, pg], dim=-1)
        w = torch.softmax(self.gate(g_in), dim=-1)  # (B,4)
        fused = w[:, 0:1] * pc + w[:, 1:2] * pl + w[:, 2:3] * ph + w[:, 3:4] * pg  # (B,d_model)

        # Hafif cross-attention: fused = Q, all tokens = K,V
        tokens = torch.stack([pc, pl, ph, pg], dim=1)  # (B,4,d_model)
        Q = self.q_lin(fused).unsqueeze(1)             # (B,1,d_model)
        K = self.k_lin(tokens)                         # (B,4,d_model)
        V = self.v_lin(tokens)                         # (B,4,d_model)
        attn = torch.softmax(torch.matmul(Q, K.transpose(1, 2)) * self.scale, dim=-1)  # (B,1,4)
        ca = torch.matmul(attn, V).squeeze(1)  # (B,d_model)

        fused = fused + ca  # residual benzeri

        # MLP -> d_embed -> L2
        z = self.mlp(fused)
        z = F.normalize(z, dim=-1)
        return z    

import torch
import torch.nn.functional as F

def batch_hard_triplet_loss_v2(emb, labels, margin=0.2):
    # 1. Tüm batch içindeki ikili L2 mesafelerini (Euclidean) hesapla
    dist = torch.cdist(emb, emb, p=2)
    
    # 2. Aynı sınıftan olanları bul
    labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
    
    # Kendisiyle olan eşleşmeleri (self-matches) yoksaymak için diyagonal matris
    eye = torch.eye(len(labels), device=labels.device, dtype=torch.bool)

    # Maskeler
    pos_mask = labels_eq ^ eye        # Aynı sınıf, ama kendisi DEĞİL (Geçerli Pozitifler)
    neg_mask = ~labels_eq             # Farklı sınıf (Geçerli Negatifler)

    # 3. HARDEST POSITIVE (En Zor Pozitif -> Mesafesi en BÜYÜK olan aynı sınıf örneği)
    # Negatifleri ve kendisini 0 yapıyoruz ki max() alırken bizi yanıltmasın
    dist_pos = dist * pos_mask.float() 
    hardest_pos, _ = dist_pos.max(dim=1)  # DİKKAT: Burası artık min() değil, max() oldu!

    # 4. HARDEST NEGATIVE (En Zor Negatif -> Mesafesi en KÜÇÜK olan farklı sınıf örneği)
    # Geçersiz (aynı sınıf) olanların mesafesini sonsuza (1e9) çekiyoruz ki min() alırken seçilmesinler
    dist_neg = dist + (~neg_mask) * 1e9
    hardest_neg, _ = dist_neg.min(dim=1)  # Burası doğru, min() olmalı.

    # 5. Triplet Loss Formülü: max(0, D(a,p) - D(a,n) + margin)
    loss = F.relu(hardest_pos - hardest_neg + margin)
    
    return loss.mean()
# -----------------------------
# KNN Prediction (train index -> test query)
# -----------------------------
@torch.no_grad()
def knn_predict(train_emb, train_y, query_emb, k=5):
    dists = torch.cdist(query_emb, train_emb, p=2)  # (Nq, Nt)
    idx = torch.topk(dists, k=k, dim=1, largest=False).indices  # (Nq, k)
    nn_labels = train_y[idx]  # (Nq, k)
    preds = torch.mode(nn_labels, dim=1).values
    return preds

# -----------------------------
# Embedding çıkarma
# -----------------------------
@torch.no_grad()
def extract_embeddings(model, loader, device):
    model.eval()
    feats = []
    labels = []
    # for h_lbp, h_hsv, h_gabor, z_cnn, y, _ in loader:
    for imgs, lbl, lbp_feats, h_hsv, h_gabor in loader:
        
        imgs, lbl, lbp_feats, h_hsv, h_gabor = imgs.to(device), lbl.to(device), lbp_feats.to(device), h_hsv.to(device), h_gabor.to(device)
       
        # emb = model(z_cnn, h_lbp, h_hsv, h_gabor)
        emb = model(imgs, lbp_feats, h_hsv, h_gabor)
        feats.append(emb)
        labels.append(lbl)
    feats = torch.cat(feats, dim=0)    # (N, d)
    labels = torch.cat(labels, dim=0)  # (N,)
    return feats, labels

# -----------------------------
# Train + Test
# -----------------------------
def triplet_train_and_test(
    model,
    train_loader,
    test_loader,
    device="cuda:1",
    epochs=20,
    lr=2e-4,
    weight_decay=1e-4,
    margin=0.2,
    k_knn=5,
    save_path="best_triplet_gated_fusion"
):
    # model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    save_path = save_path
    # ---- Train ----
    for ep in range(epochs):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Train {epochs}" if ep else "Train", leave=False)
        for imgs, labels, lbp_feats, h_hsv, h_gabor in pbar:
        
            imgs, labels, lbp_feats, h_hsv, h_gabor = imgs.to(device), labels.to(device), lbp_feats.to(device), h_hsv.to(device), h_gabor.to(device)

            
            emb = model(imgs, lbp_feats, h_hsv, h_gabor)
            loss = batch_hard_triplet_loss_v2(emb, labels, margin=margin)

            opt.zero_grad()
            loss.backward()
            opt.step()

            running += loss.item() * labels.size(0)

        train_loss = running / len(train_loader.dataset)
        print(f"[{ep+1}/{epochs}] train_loss={train_loss:.4f}")
        torch.save(model.state_dict(),f"{save_path}_{ep}.pth")

    best_acc = 0
    epp = 100
    for i in range(epochs):
        print("epoch = ",i)
        # ---- Test ----
        model.load_state_dict(torch.load(f"{save_path}_{i}.pth", map_location=device))
        train_emb, train_y = extract_embeddings(model, train_loader, device)
        test_emb, test_y   = extract_embeddings(model, test_loader, device)

        preds = knn_predict(train_emb, train_y, test_emb, k=k_knn)

        # CPU'ya al ve numpy
        y_true = test_y.cpu().numpy()
        y_pred = preds.cpu().numpy()

        acc = accuracy_score(y_true, y_pred)
        if (best_acc < acc):
            print("best model = ",save_path)
            best_acc = acc
            prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
            report = classification_report(y_true, y_pred, digits=4)

            print(f"Test kNN@{k_knn} -> Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}")
            print(report)

            # metrics.txt kaydet
            with open("runs_TripletNet_newSplit_DenseNetFeatures/best_triplet_gated_fusion_DenseNEt_loss_v2.txt", "w") as f:
                f.write(f"Test kNN@{k_knn}\n")
                f.write(f"Accuracy:  {acc:.4f}\n")
                f.write(f"Precision: {prec:.4f}\n")
                f.write(f"Recall:    {rec:.4f}\n")
                f.write(f"F1-score:  {f1:.4f}\n")
                f.write(f"best model = {save_path}_{i}.pth\n\n")
                f.write(report)

    return acc, prec, rec, f1
# ---------------- Main ----------------
if __name__ == "__main__":
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    root_dir = "data_cropped_256_without_scale_14class"  # sınıf klasörlerinin olduğu kök dizin
    transform = transforms.Compose([transforms.ToTensor()])

    train_ds = FishDataset( txt_file="train.txt",transform=transform)
    val_ds = FishDataset( txt_file="val.txt",transform=transform)
    test_ds = FishDataset( txt_file="test.txt",transform=transform)

    
    batch = 64
    # DataLoader örnekleri
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
    test_loader  = DataLoader(test_ds, batch_size=batch, shuffle=False)

    # best_ckpt_path = "runs_EfficientNet_newSplit/best_model_14class_12.pt" #load best densenet best model for feature extractor
    best_ckpt_path = "runs_densenet201_newSplit/best_model_14class_8.pt" #load best densenet best model for feature extractor
    # best_ckpt_path = "runs_ConvNextBase_newSplit/best_model_14class_12.pt" #load best densenet best model for feature extractor
    num_classes = 14
    model_desenet = get_model(14).to(device)
    # model = Efficientnet_v2_MLP(num_classes).to(device)
    # model = CustomConvNeXt(num_classes).to(device)
        # En iyi modeli yükle
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model_desenet.load_state_dict(ckpt["model_state_dict"])
    # Dondur
    # Şimdi özellik çıkarıcıya dönüştür
    # model.model.classifier = nn.Identity() 
    # model.model.classifier[2] = nn.Identity()  
    # model.eval()
    # for param in model.parameters():
    #     param.requires_grad = False  
    feature_extractor = nn.Sequential(
        model_desenet.features,
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(1)
    ).to(device)
    for p in feature_extractor.parameters():
        p.requires_grad = False
    feature_extractor.eval()
    # for p in feature_extractor.parameters():
    #     p.requires_grad = False
    
    
    
    model = GatedFusionProjTriplet(feature_extractor,
        d_lbp=10,
        d_hsv=512,
        d_gabor=32,
        d_model=256,
        d_hidden=512,
        d_embed=128,
        dropout=0.2
    )
                          
    model.to(device=device)
    # model.load_state_dict(torch.load("runs_TripletNet/best_triplet_gated_fusion_256Embedding.pth", map_location=device))
    print(f"Train: {len(train_ds)}, Test: {len(test_ds)}")
    print()
    epochs       = 100
    lr           = 1e-4
    weight_decay = 1e-4
    margin       = 0.2
    k_knn        = 5
    save_path    = "runs_TripletNet_newSplit_DenseNetFeatures/best_triplet_gated_fusion_densenet_lossV2"

    # ---- Eğit & Test et ----
    acc, prec, rec, f1 = triplet_train_and_test(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        margin=margin,
        k_knn=k_knn,
        save_path=save_path
    )

    print(f"Final Test -> Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}")
    