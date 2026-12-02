import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model,load_model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dropout, concatenate, Conv2DTranspose
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,TensorBoard
from sklearn.model_selection import train_test_split, KFold
import matplotlib.pyplot as plt
import cv2
from glob import glob
import nibabel as nib
from config import DATASET, EPOCH, BATCH_SIZE, SEED, INPUT,TYPE_MAP,CLASS_TYPE,PREDICT_FILE,MODEL_PATH,CHANNEL,VERBOSE,DROPOUT_RATE,OUTPUT
#from unet_3D import build_unet3d
import datetime
import random
from tqdm import tqdm
import gc
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
# 設定資料路徑
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 使用 CPU 訓練
IMG_HEIGHT = 512
IMG_WIDTH = 512
IMG_CHANNELS = INPUT  # 2.5D方法使用3個通道（三張連續切片）
EPOCHS = EPOCH
now_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
def draw_ROC_curve(y_true, y_predict,fold=None):
    fpr, tpr, thresholds = roc_curve(y_true, y_predict)
    precision, recall, thresholds_P_C = precision_recall_curve(y_true, y_predict)
    roc_auc = auc(fpr, tpr)
    # AP (average precision)
    ap = average_precision_score(y_true, y_predict)
    print("Average Precision (AP):", ap)

    # --------------------------------------------------------
    # 找出最佳 threshold (最大 F1)
    # --------------------------------------------------------
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-7)

    best_idx = np.argmax(f1_scores)
    best_threshold_PC = thresholds_P_C[best_idx] if best_idx < len(thresholds_P_C) else 1.0
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 1.0
    print(f"Best F1-score: {f1_scores[best_idx]:.4f}")
    print(f"Best threshold (Precision-Recall): {best_threshold_PC:.4f}")
    print(f"Best threshold (ROC): {best_threshold:.4f}")
    # --------------------------------------------------------
    # 畫 Precision-Recall Curve
    # --------------------------------------------------------
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, lw=2, label=f"AP = {ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve")
    plt.grid(True)
    plt.legend()
    plt.savefig(f'log_2d/{DATASET.split("/")[-1]}_{now_time}_Precision_Recall_curve_{fold}.png')

    
    # --------------------------------------------------------
    plt.figure()
    plt.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "--", lw=1)  # 對角線（隨機分類器）
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR / Recall)")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid()
    plt.savefig(f'log_2d/{DATASET.split("/")[-1]}_{now_time}_ROC_curve_{fold}.png')
    # plt.show()
def f1_score(y_true, y_pred):
    y_pred = tf.round(y_pred)  # 將機率轉為 0 或 1
    tp = tf.reduce_sum(tf.cast(y_true * y_pred, 'float'), axis=0)
    fp = tf.reduce_sum(tf.cast((1 - y_true) * y_pred, 'float'), axis=0)
    fn = tf.reduce_sum(tf.cast(y_true * (1 - y_pred), 'float'), axis=0)

    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    return tf.reduce_mean(f1)  # 對多類別情況取平均
# 載入和預處理資料 - 2.5D方式：每個樣本由連續的三張切片組成
def load_data_2_5d(image_files, mask_files):
    X = []
    y = []
    
    # 將所有圖像分組，以便可以獲取連續的切片
    for i in range(1, len(image_files) - 1):  # 跳過第一張和最後一張，確保每個樣本都有前中後三張
        # 載入三張連續切片作為2.5D輸入

        prev_img = image_files[i-1]/ 255.0
        curr_img = image_files[i]/ 255.0
        next_img = image_files[i+1]/ 255.0

        # 組合成三通道輸入
        combined_img = np.stack([prev_img, curr_img, next_img], axis=-1)
        
        # 載入當前切片的標記
        mask = mask_files[i]

        X.append(combined_img)
        y.append(mask)
    
    return np.array(X), np.array(y)
def load_data_2d(original_data, label_data):
    X = []
    y = []
    for i in range(len(original_data)):
    # 載入原始影像
        stack_img = np.stack([original_data[i]], axis=-1)
    # 載入標記
        mask = label_data[i]
        if mask.max() == 0:
            continue
        # 將每個切片的影像和標記分別加入列表
        X.append(stack_img)
        y.append(mask)

    return np.array(X), np.array(y)
# 載入2.5D資料
# 建立適合2.5D輸入的U-Net模型
def build_2_5d_unet_model(input_shape):
    inputs = Input(input_shape, name="input_layer")
    
    # 編碼部分
    c1 = Conv2D(16, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(inputs)
    c1 = Conv2D(16, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c1)
    p1 = MaxPooling2D((2, 2))(c1)
    
    c2 = Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p1)
    c2 = Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c2)
    p2 = MaxPooling2D((2, 2))(c2)
    
    c3 = Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p2)
    c3 = Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c3)
    p3 = MaxPooling2D((2, 2))(c3)
    
    c4 = Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p3)
    c4 = Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c4)
    p4 = MaxPooling2D((2, 2))(c4)
    
    # 橋接部分
    c5 = Conv2D(256, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p4)
    c5 = Conv2D(256, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c5)
    
    # 解碼部分
    u6 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = concatenate([u6, c4])
    c6 = Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u6)
    c6 = Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c6)
    
    u7 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = concatenate([u7, c3])
    c7 = Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u7)
    c7 = Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c7)
    
    u8 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(c7)
    u8 = concatenate([u8, c2])
    c8 = Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u8)
    c8 = Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c8)
    
    u9 = Conv2DTranspose(16, (2, 2), strides=(2, 2), padding='same')(c8)
    u9 = concatenate([u9, c1], axis=3)
    c9 = Conv2D(16, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u9)
    c9 = Conv2D(16, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c9)
    
    outputs = Conv2D(1, (1, 1), activation='sigmoid')(c9)
    
    model = Model(inputs=[inputs], outputs=[outputs])
    return model
def augment_image_mask(image, mask):
    # 水平翻轉
    if random.random() > 0.5:
        image = np.fliplr(image)
        mask = np.fliplr(mask)

    # 垂直翻轉
    if random.random() > 0.5:
        image = np.flipud(image)
        mask = np.flipud(mask)

    # 隨機旋轉 90 度的倍數
    if random.random() > 0.5:
        k = 2
        image = np.rot90(image, k)
        mask = np.rot90(mask, k)
    # print(image.shape, mask.shape)
    return image, mask
# 創建數據增強生成器
def create_data_generator(X, y, batch_size):
    while True:
        idx = np.random.choice(X.shape[0], size=batch_size, replace=False)
        batch_X = []
        batch_y = []

        for i in idx:
            image, mask = X[i], y[i]
            #image, mask = augment_image_mask(image, mask)
            batch_X.append(image)
            batch_y.append(mask)

        yield np.array(batch_X), np.array(batch_y)
def calculate_confusion(y_true, y_pred):
    """
    y_true, y_pred 可以是任何形狀，只要是 0/1 or probability。
    例如 (H,W), (H,W,C), (N,H,W,1), (N,H,W,D)
    """

    # flatten 成一維，統一處理
    y_true = np.asarray(y_true).astype(np.uint8).flatten()
    y_pred = np.asarray(y_pred).flatten()

    # 若 y_pred 是機率 → 二值化
    if y_pred.max() > 1 or y_pred.min() < 0:
        print("Warning: y_pred 有非機率值，請確認是否需要做 sigmoid/softmax")

    result_list = {"tp":[], "fp":[], "tn":[], "fn":[]}
    for threshold in [0.3,0.4,0.5,0.6,0.7]:  
        y_pred_bin = (y_pred >= threshold).astype(np.uint8)
        TP = np.sum((y_true == 1) & (y_pred_bin == 1))
        FP = np.sum((y_true == 0) & (y_pred_bin == 1))
        TN = np.sum((y_true == 0) & (y_pred_bin == 0))
        FN = np.sum((y_true == 1) & (y_pred_bin == 0))
        result_list["tp"].append(TP)
        result_list["fp"].append(FP)
        result_list["tn"].append(TN)
        result_list["fn"].append(FN)

    return result_list
# 測試模型
def test_2_5d_model(model, X_test, y_test, num_samples=5):
    # 確保有足夠的樣本
    num_samples = min(num_samples, len(X_test))
    
    # 隨機選擇樣本
    idx = np.random.choice(len(X_test), size=num_samples, replace=False)
    
    plt.figure(figsize=(15, 5 * num_samples))
    for i, idx_sample in enumerate(idx):
        x_sample = X_test[idx_sample]
        y_true = y_test[idx_sample].squeeze()
        
        # 預測
        y_pred = model.predict(x_sample[np.newaxis, ...]).squeeze()
        y_pred_binary = (y_pred > 0.5).astype(np.float32)
        
        # 繪製原始圖像 (取中間切片)
        plt.subplot(num_samples, 3, i*3 + 1)
        if INPUT == 1:
            plt.imshow(x_sample[:, :, 0], cmap='gray')  # 顯示中間切片
        else:
            plt.imshow(x_sample[:, :, 1], cmap='gray')  # 顯示中間切片
        plt.title('original')
        plt.axis('off')
        
        # 繪製真實標記
        plt.subplot(num_samples, 3, i*3 + 2)
        plt.imshow(y_true, cmap='gray')
        plt.title('read')
        plt.axis('off')
        
        # 繪製預測標記
        plt.subplot(num_samples, 3, i*3 + 3)
        plt.imshow(y_pred_binary, cmap='gray')
        plt.title('predict')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'log_2d/{DATASET.split("/")[-1]}_{now_time}_predict.png')
    plt.close()
def evaluate_model(model, X_test, y_test, fold=None):
    dice = 0
    # 輸出一般評估指標
    evaluation = model.evaluate(X_test, y_test)
    y_predict = model.predict(X_test,verbose=0)
    if OUTPUT==1:
        # dice = 2 * evaluation[3] * evaluation[2] / (evaluation[3] + evaluation[2] + 1e-7)
        # iou,dice = dice_IOU(y_test, y_predict)
        draw_ROC_curve(y_test.flatten(), y_predict.flatten(),fold=fold)
        result = calculate_confusion(y_test, y_predict)
    else:
        pass
    # print(f"Dice: {dice:.4f}  IOU: {iou:.4f}")
    for i in range(5):
        print(f"Threshold {(i+3)/10:.1f} - TP: {result['tp'][i]}, FP: {result['fp'][i]}, TN: {result['tn'][i]}, FN: {result['fn'][i]}")

# 預測單一樣本的函數 
def predict_2_5d_single_patient(model, image_paths,train=True,name=None,fold=None,threshold=0.5):

    # image_list = [f for f in nib.load(image_paths).get_fdata()]
    image_data = nib.load(image_paths)
    affine = image_data.affine
    header = image_data.header
    image_list = image_data.get_fdata()
    out_img = []

    # 預測
    for i in tqdm(range(0, image_list.shape[2])):
        image = image_list[:, :, i]
        if image.shape[0] != 512 or image.shape[1] != 512:
            img = np.zeros((512, 512))
            img[:image.shape[0], :image.shape[1]] = image
            image = img
        # image = image / 255.0
        img_input = image.reshape(1, IMG_HEIGHT, IMG_WIDTH, INPUT)
        prediction = model.predict(img_input,verbose=0).squeeze()
        if OUTPUT == 1:
            # prediction = (prediction > 0.5).astype(np.uint16)
            prediction_binary = (prediction > threshold).astype(np.uint16)
            
            out_img.append(prediction_binary)
        else:
            prediction_class = np.argmax(prediction, axis=-1).astype(np.uint16)  
            out_img.append(prediction_class)
    # print(out_img[0].shape)
    if train:
        nib.save(nib.Nifti1Image(np.array(out_img).transpose(1, 2, 0),affine=affine,header=header), f'log_2d/{DATASET.split("/")[-1]}_{now_time}_predict_{fold}.nii.gz')
    else:
        nib.save(nib.Nifti1Image(np.array(out_img).transpose(1, 2, 0),affine=affine,header=header), f'{image_paths.split("/")[0]}/{name}.nii.gz')

def convert_to_slices(original_data, label_data):
    label =[]
    original = []
    for i in range(len(label_data)):
        for j in range(label_data[i].shape[2]):
            # if label_data[i].get_fdata()[:,:,j].max() == 0:
            #     continue
            if original_data[i].shape[0]!=512 or original_data[i].shape[1]!=512:
                img = np.zeros((512, 512))
                mask = np.zeros((512, 512))
                img[:original_data[i].shape[0],:original_data[i].shape[1]] = original_data[i].get_fdata()[:,:,j]
                mask[:label_data[i].shape[0],:label_data[i].shape[1]] = label_data[i].get_fdata()[:,:,j]
            else:
                img = original_data[i].get_fdata()[:,:,j]
                mask = label_data[i].get_fdata()[:,:,j]
            if OUTPUT == 1:
                mask[mask > 0] = 1
            label.append(mask)
            original.append(img)
    return original, label

def train(K=5):
     # 載入資料
    
    dir_list = [os.path.join(DATASET,x) for x in os.listdir(DATASET) if "not_ok" not in x ]

    original_data_files = sorted([os.path.join(x, y) for x in dir_list for y in os.listdir(x) if y.startswith("original")])
    label_data_files = sorted([os.path.join(x, y) for x in dir_list for y in os.listdir(x) if TYPE_MAP[CLASS_TYPE] in y])
    if OUTPUT == 1:
        loss_function = 'binary_crossentropy'  
        metrics = [
            'accuracy',
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.BinaryIoU(name="iou"),
        ]
    
    # 2️⃣ 設定以病人為單位進行交錯驗證
    kf = KFold(n_splits=K, shuffle=True, random_state=SEED)
    results = {"iou": [], "dice": [], "recall": [], "precision": [], "auc": []}
    for fold, (train_idx, val_idx) in enumerate(kf.split(original_data_files), start=1):
        print(f"\n========== 第 {fold}/{K} 折 ==========")
        print(f"訓練病人數: {len(train_idx)}，驗證病人數: {len(val_idx)}")

        # 3️⃣ 載入訓練與驗證的病人影像
        original_train = [nib.load(original_data_files[i]) for i in train_idx]
        label_train = [nib.load(label_data_files[i]) for i in train_idx]
        original_val = [nib.load(original_data_files[i]) for i in val_idx]
        label_val = [nib.load(label_data_files[i]) for i in val_idx]
        if CLASS_TYPE == 2 :
            tentorium =  sorted([os.path.join(x, y) for x in dir_list for y in os.listdir(x) if TYPE_MAP[4] in y])
            label_tentorium_train= [nib.load(tentorium[i]) for i in train_idx]
            label_tentorium_val= [nib.load(tentorium[i]) for i in val_idx]
            label_tentorium_X_train_slices , label_tentorium_train_slices= convert_to_slices(original_train, label_tentorium_train)
            label_tentorium_X_val_slices , label_tentorium_val_slices= convert_to_slices(original_val, label_tentorium_val)
        # 轉換成 2D slice
        X_train, y_train = convert_to_slices(original_train, label_train)
        X_val, y_val = convert_to_slices(original_val, label_val)
        X_train, y_train = load_data_2d(X_train, y_train)
        X_val, y_val = load_data_2d(X_val, y_val)
        for i in range(len(y_train)):
            y_train[i] = np.logical_or(y_train[i], label_tentorium_train_slices[i]).astype(np.uint8)
        for i in range(len(y_val)):
            y_val[i] = np.logical_or(y_val[i], label_tentorium_val_slices[i]).astype(np.uint8)
        # reshape
        X_train = X_train.reshape(-1, IMG_HEIGHT, IMG_WIDTH, INPUT)
        y_train = y_train.reshape(-1, IMG_HEIGHT, IMG_WIDTH, 1)
        X_val = X_val.reshape(-1, IMG_HEIGHT, IMG_WIDTH, INPUT)
        y_val = y_val.reshape(-1, IMG_HEIGHT, IMG_WIDTH, 1)

        print("訓練集形狀:", X_train.shape, y_train.shape)
        print("驗證集形狀:", X_val.shape, y_val.shape)
        
        # 構建2.5D模型
        model = build_2_5d_unet_model((IMG_HEIGHT, IMG_WIDTH, INPUT))
    
        model.compile(optimizer=Adam(learning_rate=1e-4),
                    loss= loss_function,
                    metrics = metrics)
        
        log_dir = "D:/logs/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        tensorboard_callback = TensorBoard(log_dir=log_dir)
        # 設置回調函數
        callbacks = [
            ModelCheckpoint((f'log_2d/{DATASET.split("/")[-1]}_{now_time}_model_{TYPE_MAP[CLASS_TYPE]}_{fold}.keras'), verbose=VERBOSE, save_best_only=True),
            EarlyStopping(patience=20, verbose=VERBOSE),
            ReduceLROnPlateau(factor=0.1, patience=10, verbose=VERBOSE)
        ]

        # 訓練模型
        train_gen = create_data_generator(X_train, y_train, BATCH_SIZE)
        val_gen = create_data_generator(X_val, y_val, BATCH_SIZE)

        steps_per_epoch = len(X_train) // BATCH_SIZE
        validation_steps = len(X_val) // BATCH_SIZE

        # 如果批次大小無法整除資料集大小，確保至少有一步
        steps_per_epoch = max(1, steps_per_epoch)
        validation_steps = max(1, validation_steps)

        history = model.fit(
            train_gen,
            steps_per_epoch=steps_per_epoch,
            epochs=EPOCH,
            validation_data=val_gen,
            validation_steps=validation_steps,
            callbacks=[callbacks, tensorboard_callback],
            verbose=2
        )
        # 保存模型
        # 8️⃣ 評估模型
        print(f"📊 評估第 {fold} 折結果")
        metrics_result = model.evaluate(X_val, y_val, verbose=0)
        # dice_from_iou = [2 * iou / (iou + 1) for iou in results['iou']]
        for i, name in enumerate(model.metrics_names):
            if name in results:
                results[name].append(metrics_result[i])

        model.save(f'log_2d/{DATASET.split("/")[-1]}_{now_time}_final_model_{fold}.keras')
        print("模型訓練完成並保存!")
        tf.keras.backend.clear_session()
        gc.collect()
    # model.load_weights(f'log_2d/{DATASET.split("/")[-1]}_{now_time}_model.keras')
        model = load_model(f'log_2d/{DATASET.split("/")[-1]}_{now_time}_model_{TYPE_MAP[CLASS_TYPE]}_{fold}.keras')
    # 評估模型
        evaluate_model(model, X_val, y_val, fold=fold)

        predict_2_5d_single_patient(model, PREDICT_FILE, fold=fold)
    # return model
    print("\n=========== ✅ K-Fold 結果統計 ===========")
    if len(results["dice"]) == 0 and len(results["iou"]) > 0:
        results["dice"] = [2 * v / (1 + v) for v in results["iou"]]

    num_folds = len(results["iou"])
    for i in range(num_folds):
        print(  f"Fold {i+1}: "
                f"IoU={results['iou'][i]:.4f}, "
                f"Dice={results['dice'][i]:.4f}, "
                f"Recall={results['recall'][i]:.4f}, "
                f"Precision={results['precision'][i]:.4f}, "
                f"AUC={results['auc'][i]:.4f}, "
                f"self dice={results['precision'][i]*results['recall'][i]*2/(results['precision'][i]+results['recall'][i]+1e-7):.4f}, "
                f"self iou={results['precision'][i]*results['recall'][i]/(results['precision'][i]+results['recall'][i]-results['precision'][i]*results['recall'][i]+1e-7):.4f}"
                )
    for key, values in results.items():
        if len(values) > 0:
            print(f"{key.upper():<10} 平均 = {np.mean(values):.4f} ± {np.std(values):.4f}")

    print("🎯 交錯實驗完成！")
    
# 新增函數：用於批次處理和儲存 NIfTI 檔案 (使用指定的根目錄)
def process_and_save_prediction(model, image_path, output_dir):
    try:
        # 1. 執行預測
        out_img_array, affine, header = predict_2_5d_single_patient(model, image_path)
        
        # 2. 獲取病人ID並構造檔名 (從 image_path 的父資料夾獲取)
        patient_dir_name = os.path.basename(os.path.dirname(image_path))
        
        # 建立輸出目錄
        os.makedirs(output_dir, exist_ok=True)

        # 構造唯一的儲存檔名
        save_name = os.path.join(output_dir, f'{patient_dir_name}_{now_time}_predict.nii.gz')

        # 3. 儲存 NIfTI 檔案
        if out_img_array.size > 0:
            # 將切片堆疊回 3D 體積 (W, H, D)
            nib.save(
                nib.Nifti1Image(out_img_array.transpose(1, 2, 0), affine=affine, header=header),
                save_name
            )
            print(f"✅ 成功儲存 {patient_dir_name} 的預測結果: {save_name}")
        else:
            print(f"⚠️ 病例 {patient_dir_name} 沒有生成有效的預測切片，跳過儲存。")
            
    except Exception as e:
        print(f"❌ 預測或儲存失敗 {image_path}: {e}")


if __name__ == "__main__":
        # model = train()
    train()
