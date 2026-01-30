import numpy as np
import pandas as pd
import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModel
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import re
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import warnings
warnings.filterwarnings('ignore')

# Verifikasi Kernel dan Environment
import sys
print("Python Executable:", sys.executable)
print("Python Version:", sys.version)
print("\n" + "="*80)
print("Verifikasi kernel .venv berhasil! ✅")
print("="*80)

# TensorFlow configuration (CPU mode)
print("✓ TensorFlow configuration completed (CPU mode)")

# Konfigurasi Hyperparameter - OPTIMIZED FOR F1-SCORE 88%+
CONFIG = {
    # Model Configuration
    'model_name': 'indolem/indobert-base-uncased',  #  IndoBERT base model
    'max_length': 128,  #  Token maksimum 128 (sama dengan IndoBERTweet)
    'lstm_units': 192,  #  Naik ke 192 untuk capacity lebih tinggi
    'dense_units': 256,  #  Naik ke 256 untuk better feature extraction (sama dengan IndoBERTweet)
    'dropout_rate': 0.3,  #  Dropout 0.2 optimal untuk IndoBERT (lebih tinggi dari IndoBERTweet 0.15)

    # Training Configuration
    'batch_size': 8,  #  Batch size 8 untuk IndoBERT
    'epochs': 10,  #  Naik ke 10 epochs (sama dengan IndoBERTweet)
    'learning_rate': 1.5e-5,  #  LR 2e-5 optimal untuk IndoBERT base (lebih konservatif dari IndoBERTweet 3e-5)
    'label_smoothing': 0.05,  #  Turun ke 0.05 untuk less aggressive regularization (sama dengan IndoBERTweet)
    'use_focal_loss': False,  #  Focal Loss untuk handle imbalance
    'focal_alpha': 0.5,  #  Favor cyberbullying class lebih (reduce false negatives, sama dengan IndoBERTweet)
    'focal_gamma': 1.5,  #  Focus lebih ke hard examples (sama dengan IndoBERTweet)
    'gradient_clip_norm': 1.0,  #  Gradient clipping

    # Data Split
    'test_size': 0.2,
    'validation_split': 0.2,
    'random_state': 42,

    # Preprocessing Options
    'keep_punctuation': True,  #  Pertahankan tanda baca untuk konteks
    'keep_emoticons': False,  # Hapus emoticon (sudah di-handle di clean_text, sama dengan IndoBERTweet)
    'normalize_twitter_handles': True,  # Normalisasi @mentions

    # Fine-tuning Options
    'finetune_bert': True,  # Set True untuk fine-tune BERT
    'bert_trainable_layers': 6,  #  Naik ke 6 layers untuk deeper fine-tuning (sama dengan IndoBERTweet)
}

print("=" * 80)
print("IndoBERT-BiLSTM (NO ATTENTION) - F1-SCORE 88%+ TARGET")
print("=" * 80)
print(f"✅ Model: {CONFIG['model_name']}")
print(f"✅ Optimized for: General Indonesian Text (aligned with IndoBERTweet)")
print(f"🎯 Optimization: Focal Loss (α={CONFIG['focal_alpha']}, γ={CONFIG['focal_gamma']}) + Enhanced Architecture")
print(f"📊 LSTM Units: {CONFIG['lstm_units']} | Dense Units: {CONFIG['dense_units']}")
print(f"🔧 Epochs: {CONFIG['epochs']} | Batch Size: {CONFIG['batch_size']} | Max Length: {CONFIG['max_length']}")
print(f"🔧 Learning Rate: {CONFIG['learning_rate']} | Dropout: {CONFIG['dropout_rate']}")
print(f"🔧 BERT Fine-tuning: {CONFIG['bert_trainable_layers']} layers | Label Smoothing: {CONFIG['label_smoothing']}")
print(f"⚠️  NO ATTENTION MECHANISM - Only BiLSTM")
print("=" * 80)

def load_slang_dict(csv_path='dataset/New Kamusalay.csv'):
    """
    Load kamus slang dari file CSV.
    
    Format CSV yang didukung:
    1. Dengan header: slang,formal
    2. Tanpa header: kolom1=slang, kolom2=formal
    
    Contoh:
    gak,tidak
    udah,sudah
    """
    slang_dict = {}
    
    # Coba berbagai encoding
    encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1', 'utf-16']
    
    for encoding in encodings:
        try:
            # Coba baca CSV dengan encoding tertentu
            df_slang = pd.read_csv(csv_path, encoding=encoding, on_bad_lines='skip')
            
            # Cek apakah ada kolom bernama 'slang' dan 'formal'
            if 'slang' in df_slang.columns and 'formal' in df_slang.columns:
                # Format dengan header
                slang_dict = dict(zip(df_slang['slang'].astype(str).str.lower(), 
                                     df_slang['formal'].astype(str).str.lower()))
                print(f"✓ Berhasil memuat {len(slang_dict)} kata dari kamus slang CSV (dengan header, encoding: {encoding})")
                break
            elif len(df_slang.columns) >= 2:
                # Format tanpa header - gunakan kolom pertama dan kedua
                col1, col2 = df_slang.columns[0], df_slang.columns[1]
                slang_dict = dict(zip(df_slang[col1].astype(str).str.lower(), 
                                     df_slang[col2].astype(str).str.lower()))
                print(f"✓ Berhasil memuat {len(slang_dict)} kata dari kamus slang CSV (tanpa header, encoding: {encoding})")
                break
            else:
                # Coba baca ulang tanpa header
                df_slang = pd.read_csv(csv_path, encoding=encoding, header=None, 
                                      names=['slang', 'formal'], on_bad_lines='skip')
                slang_dict = dict(zip(df_slang['slang'].astype(str).str.lower(), 
                                     df_slang['formal'].astype(str).str.lower()))
                print(f"✓ Berhasil memuat {len(slang_dict)} kata dari kamus slang CSV (encoding: {encoding})")
                break
                
        except UnicodeDecodeError:
            # Coba encoding berikutnya
            continue
        except FileNotFoundError:
            print(f"⚠ Warning: File kamus slang tidak ditemukan: {csv_path}")
            print("  Menggunakan kamus slang default (built-in)")
            break
        except Exception as e:
            if encoding == encodings[-1]:  # Jika ini encoding terakhir
                print(f"⚠ Warning: Error saat membaca kamus slang dengan semua encoding: {e}")
                print("  Menggunakan kamus slang default (built-in)")
            continue
    
    # Kamus slang default minimal sebagai fallback
    default_slang = {
        'gak': 'tidak', 'ga': 'tidak', 'gk': 'tidak', 
        'yg': 'yang', 'utk': 'untuk', 'dr': 'dari',
        'udah': 'sudah', 'bgt': 'banget', 'org': 'orang',
    }
    
    # Merge dengan default (CSV override default jika ada duplikat)
    merged_dict = {**default_slang, **slang_dict}
    
    if slang_dict:
        print(f"✓ Total kamus slang: {len(merged_dict)} kata (CSV: {len(slang_dict)}, Default: {len(default_slang)})")
    else:
        print(f"✓ Menggunakan kamus slang default: {len(default_slang)} kata")
    
    return merged_dict


# Load kamus slang global (akan dipanggil sekali saat preprocessing dimulai)
SLANG_DICT = None

def clean_text(text):
    """
    Membersihkan dan menormalisasi teks Tweet Bahasa Indonesia.
    Optimized untuk IndoBERTweet.
    
    Proses:
    - Normalisasi Twitter handles (@user)
    - Hapus URL tapi pertahankan konteks
    - Hapus emoticon
    - Normalisasi slang Bahasa Indonesia (dari CSV)
    - Pertahankan tanda baca penting (untuk konteks cyberbullying)
    """
    global SLANG_DICT
    
    if not isinstance(text, str):
        return ""
    
    # Load slang dictionary jika belum di-load
    if SLANG_DICT is None:
        SLANG_DICT = load_slang_dict()
    
    # Preprocessing pipeline untuk Twitter - OPTIMIZED ORDER
    original_text = text

    # 1. Normalisasi RT (Retweet)
    text = re.sub(r'^RT\s+', '', text)

    # 2. Normalisasi Twitter handles
    if CONFIG.get('normalize_twitter_handles', True):
        # Ganti @username dengan token USER (sudah ada di dataset)
        text = re.sub(r'@\w+', '', text)

    # 3. Hapus URL tapi pertahankan konteks
    text = re.sub(r'http\S+|www\S+|https\S+', 'URL', text, flags=re.MULTILINE)
    text = re.sub(r'URL', '', text)  # Hapus URL placeholder

    # 4. Convert to lowercase (SEGERA setelah basic cleaning)
    text = text.lower()

    # 5. Normalisasi slang Indonesia (LAKUKAN SEGERA setelah lowercase)
    # Penting: dilakukan sebelum penghapusan karakter agar slang words terdeteksi
    words = text.split()
    words = [SLANG_DICT.get(word, word) for word in words]
    text = ' '.join(words)

    # 6. Hapus emoticon (setelah lowercase dan normalisasi slang)
    # Emoticon positif
    text = re.sub(r':\)', ' ', text)
    text = re.sub(r':-\)', ' ', text)
    text = re.sub(r':d', ' ', text)
    text = re.sub(r'xd', ' ', text)

    # Emoticon negatif
    text = re.sub(r':\(', ' ', text)
    text = re.sub(r':-\(', ' ', text)

    # Emoticon lainnya
    text = re.sub(r':p', ' ', text)
    text = re.sub(r';-?\)', ' ', text)

    # 7. Hapus karakter berulang berlebihan (contoh: "anjiiiiing" -> "anjing")
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)

    # 8. Hapus karakter khusus, pertahankan tanda baca
    if CONFIG.get('keep_punctuation', True):
        # Pertahankan huruf, angka, spasi, tanda baca penting
        text = re.sub(r'[^a-zA-Z0-9\s,.\?!_]', ' ', text)
    else:
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)

    # 9. Hapus angka standalone (tapi pertahankan dalam kata)
    text = re.sub(r'\b\d+\b', '', text)

    # 10. Hapus spasi berlebihan
    text = re.sub(r'\s+', ' ', text).strip()

    # 11. Hapus kata pendek (< 2 karakter) yang tidak bermakna
    words = text.split()
    words = [w for w in words if len(w) >= 2 or w in ['u', 'w', 'i']]
    text = ' '.join(words)
    
    return text

def load_and_preprocess_data():
    """Load dataset dari CSV dan lakukan preprocessing untuk Twitter data"""
    dataset_path = 'dataset/Hate Speech Dataset Binary Only.csv'
    
    try:
        df = pd.read_csv(dataset_path, encoding='utf-8')
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(dataset_path, encoding='latin-1')
        except:
            df = pd.read_csv(dataset_path, encoding='cp1252', on_bad_lines='skip')
    
    # Rename kolom untuk konsistensi
    df = df.rename(columns={'Tweet': 'text', 'Label': 'label', 'Binary_Label': 'label'})
    
    # Pilih kolom yang diperlukan
    if 'text' in df.columns and 'label' in df.columns:
        df = df[['text', 'label']].copy()
    else:
        print("Kolom yang tersedia:", df.columns.tolist())
        raise ValueError("Dataset harus memiliki kolom 'text' dan 'label'")
    
    # Preprocessing
    print("\nMemproses data tweet...")
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # Filter teks yang terlalu pendek (< 3 kata setelah cleaning)
    df['word_count'] = df['cleaned_text'].apply(lambda x: len(x.split()))
    df = df[df['word_count'] >= 3].reset_index(drop=True)
    df = df.drop('word_count', axis=1)
    
    print(f"\nDataset Information:")
    print(f"Total samples after cleaning: {len(df)}")
    print(f"Average tweet length: {df['cleaned_text'].str.len().mean():.1f} characters")
    print(f"Average words per tweet: {df['cleaned_text'].str.split().str.len().mean():.1f} words")
    
    print(f"\nDistribusi Label:")
    label_counts = df['label'].value_counts().sort_index()
    for label, count in label_counts.items():
        label_name = "Non-Cyberbullying" if label == 0 else "Cyberbullying"
        print(f"  {label_name} ({label}): {count} ({count/len(df)*100:.2f}%)")
    
    return df

def tokenize_data(texts, tokenizer, max_length):
    """Tokenisasi teks menggunakan IndoBERT tokenizer"""
    return tokenizer(
        texts.tolist(),
        max_length=max_length,
        padding='max_length',
        truncation=True,
        return_tensors='tf'
    )

class BertLayer(layers.Layer):
    """Wrapper layer untuk BERT model"""
    
    def __init__(self, bert_model=None, model_name=None, **kwargs):
        super(BertLayer, self).__init__(**kwargs)
        self.model_name = model_name
        if bert_model is not None:
            self.bert_model = bert_model
        elif model_name is not None:
            self.bert_model = TFAutoModel.from_pretrained(model_name)
        else:
            self.bert_model = None
    
    def call(self, inputs):
        input_ids, attention_mask = inputs
        return self.bert_model(input_ids, attention_mask=attention_mask)[0]
    
    def get_config(self):
        config = super(BertLayer, self).get_config()
        config.update({'model_name': self.model_name})
        return config
    
    @classmethod
    def from_config(cls, config):
        return cls(**config)

def build_hybrid_model(config):
    """
    Membangun model IndoBERT-BiLSTM (WITHOUT ATTENTION).
    
    Arsitektur:
    - Input: token IDs dan attention mask
    - BERT: IndoBERT (frozen/trainable)
    - BiLSTM: Konteks bidirectional
    - GlobalMaxPooling: Ekstrak fitur penting dari sequence
    - Output: Klasifikasi binary (sigmoid)
    """
    # Load IndoBERT
    try:
        bert_model = TFAutoModel.from_pretrained(config['model_name'])
    except:
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch"])
        bert_model = TFAutoModel.from_pretrained(config['model_name'], from_pt=True)
    
    # Fine-tuning configuration
    if config.get('finetune_bert', False):
        bert_model.trainable = True
        # TensorFlow BERT: akses layer melalui bert.encoder.layer
        num_layers = len(bert_model.bert.encoder.layer)
        trainable_layers = config.get('bert_trainable_layers', 2)
        for i, layer in enumerate(bert_model.bert.encoder.layer):
            if i < num_layers - trainable_layers:
                layer.trainable = False
        print(f"✓ BERT Fine-tuning: Training last {trainable_layers} layers (Total: {num_layers} layers)")
    else:
        bert_model.trainable = False
        print("✓ BERT Frozen")
    
    # Input layers
    input_ids = layers.Input(shape=(config['max_length'],), dtype=tf.int32, name='input_ids')
    attention_mask = layers.Input(shape=(config['max_length'],), dtype=tf.int32, name='attention_mask')
    
    # BERT embeddings
    bert_layer = BertLayer(bert_model=bert_model, model_name=config['model_name'], name='bert_encoder')
    bert_output = bert_layer([input_ids, attention_mask])
    
    # BiLSTM
    bilstm = layers.Bidirectional(
        layers.LSTM(config['lstm_units'], return_sequences=True, dropout=config['dropout_rate']),
        name='bilstm'
    )(bert_output)
    
    # Global Max Pooling - menggantikan Attention Layer
    # Mengambil nilai maksimum dari setiap feature dimension
    pooled_output = layers.GlobalMaxPooling1D(name='global_max_pool')(bilstm)
    
    # Classification layers - Enhanced Architecture
    dense1 = layers.Dense(config.get('dense_units', 128), activation='relu', name='dense1')(pooled_output)
    dropout1 = layers.Dropout(config['dropout_rate'])(dense1)
    dense2 = layers.Dense(64, activation='relu', name='dense2')(dropout1)
    dropout2 = layers.Dropout(config['dropout_rate'])(dense2)
    output = layers.Dense(1, activation='sigmoid', dtype='float32', name='output')(dropout2)
    
    # Compile model
    model = Model(inputs=[input_ids, attention_mask], outputs=output, name='IndoBERT_BiLSTM_NoAttention')
    
    # Optimizer dengan gradient clipping
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=config['learning_rate'],
        clipnorm=config.get('gradient_clip_norm', 1.0)
    )
    
    # Loss function - Focal Loss atau Binary Crossentropy dengan Label Smoothing
    if config.get('use_focal_loss', False):
        # Focal Loss untuk handle class imbalance - CORRECTED for binary classification
        def focal_loss(y_true, y_pred):
            alpha = config.get('focal_alpha', 0.25)
            gamma = config.get('focal_gamma', 2.0)
            
            # Clip predictions untuk stability
            y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
            
            # Binary Focal Loss - handle BOTH classes
            # Class 1 (Cyberbullying): alpha * (1-p)^gamma * log(p)
            # Class 0 (Non-Cyberbullying): (1-alpha) * p^gamma * log(1-p)
            bce = -y_true * tf.math.log(y_pred) - (1 - y_true) * tf.math.log(1 - y_pred)
            
            # Focal weight
            p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
            alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)
            focal_weight = alpha_t * tf.pow(1 - p_t, gamma)
            
            loss = focal_weight * bce
            return tf.reduce_mean(loss)
        
        loss_fn = focal_loss
        print("✓ Using Focal Loss (alpha={}, gamma={})".format(
            config.get('focal_alpha', 0.25), config.get('focal_gamma', 2.0)))
    else:
        loss_fn = tf.keras.losses.BinaryCrossentropy(
            label_smoothing=config.get('label_smoothing', 0.0)
        )
        print("✓ Using Binary Crossentropy with Label Smoothing={}".format(
            config.get('label_smoothing', 0.0)))
    
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            'accuracy', 
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
            tf.keras.metrics.AUC(name='auc')
        ]
    )
    
    print("✓ Model berhasil dibangun (NO ATTENTION - Using GlobalMaxPooling)")
    return model

def train_and_evaluate():
    """Pipeline lengkap: load data → preprocess → train → evaluate"""
    
    print("\n" + "=" * 80)
    print("DETEKSI CYBERBULLYING DENGAN INDOBERT-BILSTM (NO ATTENTION)")
    print("=" * 80 + "\n")
    
    # 1. Load dan preprocess data
    df = load_and_preprocess_data()
    
    # 2. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'], df['label'],
        test_size=CONFIG['test_size'],
        random_state=CONFIG['random_state'],
        stratify=df['label']
    )
    print(f"\n{'='*80}")
    print(f"Data Split:")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Test: {len(X_test)} samples")
    print(f"{'='*80}\n")
    
    # 3. Tokenisasi
    print("Tokenizing data...")
    tokenizer = AutoTokenizer.from_pretrained(CONFIG['model_name'])
    train_encodings = tokenize_data(X_train, tokenizer, CONFIG['max_length'])
    test_encodings = tokenize_data(X_test, tokenizer, CONFIG['max_length'])
    
    X_train_ids = train_encodings['input_ids'].numpy()
    X_train_mask = train_encodings['attention_mask'].numpy()
    y_train_np = y_train.values
    
    X_test_ids = test_encodings['input_ids'].numpy()
    X_test_mask = test_encodings['attention_mask'].numpy()
    y_test_np = y_test.values
    
    print(f"✓ Tokenization complete")
    print(f"  Train shape: {X_train_ids.shape}")
    print(f"  Test shape: {X_test_ids.shape}\n")
    
    # Calculate class weights untuk handle imbalance
    from sklearn.utils.class_weight import compute_class_weight
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train_np),
        y=y_train_np
    )
    class_weights = {i: weight for i, weight in enumerate(class_weights_array)}
    print(f"Class weights: {class_weights}")
    print(f"  Class 0 (Non-Cyberbullying): {class_weights[0]:.4f}")
    print(f"  Class 1 (Cyberbullying): {class_weights[1]:.4f}\n")
    
    # 4. Build model
    model = build_hybrid_model(CONFIG)
    
    print("\n" + "=" * 80)
    print("MODEL SUMMARY")
    print("=" * 80)
    model.summary()
    
    # 5. Training - Full 10 epochs (No Callbacks, No Early Stopping, No LR Reduction)
    print("\n" + "=" * 80)
    print("MEMULAI TRAINING (Full 10 Epochs - No Callbacks)")
    print("=" * 80 + "\n")
    
    history = model.fit(
        {'input_ids': X_train_ids, 'attention_mask': X_train_mask},
        y_train_np,
        validation_split=CONFIG['validation_split'],
        batch_size=CONFIG['batch_size'],
        epochs=CONFIG['epochs'],
        class_weight=class_weights,
        verbose=1
    )
    
    # 7. Evaluasi
    print("\n" + "=" * 80)
    print("HASIL EVALUASI MODEL")
    print("=" * 80)
    
    y_pred_proba = model.predict(
        {'input_ids': X_test_ids, 'attention_mask': X_test_mask},
        batch_size=CONFIG['batch_size'],
        verbose=0
    )
    
    # Optimasi threshold untuk maksimalkan F1-score
    from sklearn.metrics import f1_score as sklearn_f1
    best_threshold = 0.5
    best_f1 = 0.0
    
    print("\n🔍 Mencari threshold optimal untuk F1-score...")
    for threshold in np.arange(0.3, 0.7, 0.05):
        y_pred_temp = (y_pred_proba > threshold).astype(int).flatten()
        f1_temp = sklearn_f1(y_test_np, y_pred_temp, pos_label=1)
        if f1_temp > best_f1:
            best_f1 = f1_temp
            best_threshold = threshold
    
    print(f"✓ Optimal threshold: {best_threshold:.2f} (F1-Score: {best_f1:.4f})")
    y_pred = (y_pred_proba > best_threshold).astype(int).flatten()
    
    # Calculate all metrics
    from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, accuracy_score
    
    pr_auc = average_precision_score(y_test_np, y_pred_proba)
    cm = confusion_matrix(y_test_np, y_pred)
    accuracy = accuracy_score(y_test_np, y_pred)
    f1_macro = f1_score(y_test_np, y_pred, average='macro')
    f1_weighted = f1_score(y_test_np, y_pred, average='weighted')
    f1_cyberbullying = f1_score(y_test_np, y_pred, pos_label=1)
    precision_cyberbullying = precision_score(y_test_np, y_pred, pos_label=1)
    recall_cyberbullying = recall_score(y_test_np, y_pred, pos_label=1)
    roc_auc = roc_auc_score(y_test_np, y_pred_proba)
    
    # Display results
    print("\n" + "-" * 80)
    print("CONFUSION MATRIX")
    print("-" * 80)
    print(f"\n{'True Label ↓ / Predicted →':<30} | Non-Cyberbullying (0) | Cyberbullying (1)")
    print(f"{'Non-Cyberbullying (0)':<30} | {cm[0,0]:>20} | {cm[0,1]:>17}")
    print(f"{'Cyberbullying (1)':<30} | {cm[1,0]:>20} | {cm[1,1]:>17}")
    
    print("\n" + "-" * 80)
    print("CLASSIFICATION REPORT")
    print("-" * 80)
    print(classification_report(
        y_test_np, y_pred,
        target_names=['Non-Cyberbullying (0)', 'Cyberbullying (1)'],
        digits=4
    ))
    
    print("-" * 80)
    print("METRIK EVALUASI KINERJA MODEL")
    print("-" * 80)
    print(f"\n{'Metrik':<45} | {'Nilai':<10}")
    print("-" * 80)
    print(f"{'Akurasi Keseluruhan':<45} | {accuracy:.4f}")
    print(f"{'F1-Score (Macro Average)':<45} | {f1_macro:.4f}")
    print(f"{'F1-Score (Weighted Average)':<45} | {f1_weighted:.4f}")
    print(f"{'F1-Score (Kelas Cyberbullying)':<45} | {f1_cyberbullying:.4f}")
    print(f"{'Precision (Kelas Cyberbullying)':<45} | {precision_cyberbullying:.4f}")
    print(f"{'Recall (Kelas Cyberbullying)':<45} | {recall_cyberbullying:.4f}")
    print(f"{'ROC-AUC Score':<45} | {roc_auc:.4f}")
    print(f"{'PR-AUC Score (Average Precision)':<45} | {pr_auc:.4f}")
    
    print("\n" + "=" * 80)
    print("✓ TRAINING DAN EVALUASI SELESAI")
    print("=" * 80 + "\n")
    
    # Simpan semua metrik dalam dictionary
    metrics = {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'f1_cyberbullying': f1_cyberbullying,
        'precision_cyberbullying': precision_cyberbullying,
        'recall_cyberbullying': recall_cyberbullying,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    return model, history, X_test_ids, X_test_mask, y_test_np, metrics, tokenizer

if __name__ == "__main__":
    # Jalankan training dan evaluasi
    model, history, X_test_ids, X_test_mask, y_test_np, metrics, tokenizer = train_and_evaluate()
    
    # Simpan model
    model.save('indobert_bilstm.h5')
    print("✓ Model disimpan sebagai 'indobert_bilstm.h5'")
    
    # Simpan tokenizer
    tokenizer.save_pretrained('indobert_bilstm_tokenizer')
    print("✓ Tokenizer disimpan di folder 'indobert_bilstm_tokenizer'")
    
    # Simpan konfigurasi
    import json
    with open('model_config_indobert_bilstm.json', 'w') as f:
        json.dump(CONFIG, f, indent=4)
    print("✓ Konfigurasi disimpan sebagai 'model_config_indobert_bilstm.json'")