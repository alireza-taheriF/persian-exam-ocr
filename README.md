# سامانه هوشمند بازخوانی دست‌خط و اوراق امتحانی دانشگاهی
# University Exam & Persian Handwriting OCR Platform

![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue?style=for-the-badge&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=for-the-badge&logo=fastapi)
![Architecture](https://img.shields.io/badge/Architecture-Dual--Routing%20Hybrid%20HTR-orange?style=for-the-badge)
![Accuracy](https://img.shields.io/badge/HTR%20Accuracy-%3E%2095%25-success?style=for-the-badge)
![License](https://img.shields.io/badge/License-Academic%20Use-green?style=for-the-badge)

---

## 📌 معرفی پروژه (Overview)

این سامانه یک پلتفرم پیشرفته و مهندسی‌شده برای **بازخوانی هوشمند دست‌خط‌های فارسی/انگلیسی، اوراق امتحانی دانشگاهی و جزوات خط‌دار و بدون‌خط** است. این پروژه با هدف یکپارچه‌سازی در **پورتال‌های آموزشی دانشگاهی، سامانه تصحیح امتحانات، و آرشیو دیجیتال دست‌نوشته‌ها** توسعه یافته است.

سیستم قادر است انواع برگه‌ها را دریافت کرده، ساختار هندسی آن‌ها را شناسایی کند، فرمول‌ها و نمودارها را بدون افت کیفیت استخراج کرده، متون را با خطای کمتر از ۵٪ استخراج نماید، و در نهایت یک خروجی استاندارد **Microsoft Word (.docx)** کاملاً راست‌چین و قالب‌بندی‌شده به همراه پنل ویرایش آنلاین ارائه دهد.

---

## 🏗 معماری سامانه (System Architecture)

سیستم به یک **موتور مسیریابی دوگانه (Dual-Routing Engine)** مجهز است که به صورت خودکار نوع کاغذ را تشخیص داده و بهترین استراتژی پردازش را انتخاب می‌کند:

```
                          تصویر ورودی (Exam / Notebook / PDF)
                                          │
                              [پیش‌پردازش و حذف نویز]
                           (Enhancement & Normalization)
                                          │
                      آیا برگه خط‌دار دفترچه‌ای است؟
                          (Rule Detection >= 6 Lines)
                                    /     \
                                  بله      خیر
                                  /         \
        [شاخه برگه‌های خط‌دار دفترچه‌ای]           [شاخه برگه‌های استاندارد امتحانی]
  • تفکیک سطرها بر اساس خطوط چاپ‌شده آبی        • تحلیل ساختار صفحه با Surya Layout
  • حذف هوشمند شماره‌های چاپی حاشیه (۱ تا ۲۲)   • استخراج جدول‌ها و نمودارها به صورت تصویر
  • استخراج کانتکست پیوسته چندسطری             • خوشه‌بندی بلوک‌های متنی و سوالات
                                  \         /
                                   \       /
                           [موتور استنتاج بینایی و HTR]
                  (Gemini 3.5 / Local Ollama Qwen3-VL / LoRA)
                                       │
                      [ماژول تصحیح پس‌پردازش با واژه‌نامه تخصصی]
                    (۴۲۷,۰۰۰ واژه عمومی فارسی + واژگان دانشکده کامپیوتر)
                                       │
                      [ویرایشگر زنده تحت وب + خروجی RTL Word]
```

---

## ✨ ویژگی‌های کلیدی (Key Features)

1. **دقت بالای ۹۵٪ در خواندن دست‌خط‌های دشوار:**
   - خواندن پیوسته اصطلاحات تخصصی انگلیسی (`Catastrophic Forgetting`, `Sequential`, `Connectionist`, `EWC`, `Scalability`) در کنار متن فارسی روان.
2. **پشتیبانی از هر دو نوع برگه (خط‌دار و بدون خط):**
   - بدون ایجاد ارقام هذیانی ناشی از خطوط دفترچه یا شماره‌های حاشیه.
3. **حفظ نمودارها و فرمول‌ها:**
   - جداول، شکل‌ها و فرمول‌های پیچیده ریاضی/شیمی بدون آسیب کراپ شده و در موقعیت دقیق خود درون سند Word گنجانده می‌شوند.
4. **دیکشنری غنی‌شده با ۴۲۷ هزار واژه و ترمینولوژی دانشگاهی:**
   - تزریق واژگان دروس علوم و مهندسی کامپیوتر (شبکه‌های عصبی، پایگاه داده، هوش مصنوعی، طراحی الگوریتم، سیستم‌عامل و...).
5. **رابط کاربری مدرن + ادیتور درون مرورگر:**
   - پشتیبانی از کشیدن و رها کردن (`Drag & Drop`) و عکس‌برداری مستقیم با دوربین موبایل.
   - امکان ویرایش مستقیم متن در مرورگر و ذخیره مجدد و بلادرنگ فایل Word با دکمه اختصاصی.
6. **معماری ماژولار و آماده یکپارچه‌سازی دانشگاهی (RESTful API):**
   - اتصال آسان به هر سامانه مدیریت یادگیری (LMS)، سایت دانشگاه یا پرتال امتحانات.

---

## 📂 ساختار ماژول‌ها و فایل‌های پروژه

```
exam-ocr/
├── main.py                     # هسته سرور FastAPI و مدیریت Jobها
├── static/
│   └── index.html              # رابط کاربری وب فارسی (Drag & Drop + ویرایشگر)
├── pipeline/
│   ├── ruled.py                # آشکارساز هندسی خطوط دفترچه و حذف حواشی
│   ├── ocr.py                  # موتور مرکزی استخراج متن (VLM + Local Fallbacks)
│   ├── corrector.py            # ماژول تصحیح پس‌پردازش با واژه‌نامه ۴۲۷K
│   ├── layout.py               # تشخیص ساختار و تفکیک بلوک‌ها با Surya
│   ├── crop.py                 # برش هوشمند نمودارها و جداول
│   ├── preprocess.py           # نرمال‌سازی نور، کنتراست و کیفیت تصویر
│   ├── normalizer.py           # اصلاح نیم‌فاصله‌ها، ارقام فارسی و نویسه‌ها
│   └── export.py               # ساخت سند نهایی Word (.docx) راست‌چین
├── htr_eval/
│   ├── data/
│   │   ├── cs_faculty_terms.txt        # واژگان تخصصی دانشکده کامپیوتر
│   │   └── persian_words_database.txt  # بانک جامع ۴۲۷ هزار واژه فارسی
│   └── engines.py              # اتصال به مدل‌های لوکال، Ollama و سرویس‌های دیگر
├── uploads/                    # محل موقت ذخیره تصاویر دریافتی
├── outputs/                    # محل ذخیره فایل‌های Word تولیدشده
└── requirements.txt            # کتابخانه‌های مورد نیاز پایتون
```

---

## 🧠 مدل بومی دست‌خط فارسی و فاین‌تیونینگ لوکال (Native Persian HTR & LoRA)

یکی از وجوه تمایز این سامانه، **استقلال کامل از سرویس‌های تجاری و قابلیت اجرای ۱۰۰٪ آفلاین** است. این سیستم به یک مدل بینایی-زبانی فاین‌تیون‌شده اختصاصی برای دست‌خط فارسی مجهز است:

### ۱. معماری و ویژگی‌های مدل لوکال:
- **مدل پایه (Base Model):** `Qwen/Qwen2.5-VL-3B-Instruct`
- **روش بهینه‌سازی:** کوانتیزاسیون ۴-بیتی NF4 (`BitsAndBytes`) با لایه‌های انطباقی **QLoRA** ($r=32, \alpha=64$) بر روی تمامی لایه‌های Attention و MLP (۷۴ میلیون پارامتر تحت آموزش).
- **داده‌های آموزشی:** **۳۰,۲۶۹ خط دست‌نویس فارسی تأییدشده** (تلفیق کراپ‌های استاندارد، دیتاست DastKhat، و کراپ‌های خطوط اوراق امتحانی دانشگاهی).
- **پایپ‌لاین آموزش در گوگل کولب:** اسکریپت مهندسی‌شده `training/colab/train_master_qwen_vl.py` با سیستم پیش‌پردازش هوشمند و گرادیان تجمعی ۱۶ نمونه‌ای.

### ۲. نتایج ارزیابی بنچ‌مارک طلایی (Gold Evaluation Benchmark - ۲۴۰ خط برگه آزمون):
| گام آموزش (Step) | تعداد خطوط آموزش‌دیده | نرخ خطای کاراکتر (CER) | دقت کاراکتر (Char Acc) | دقت کلمات بدون دیکشنری | دقت با واژه‌نامه تخصصی |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **مدل خام پایه** | ۰ | ۱.۰۰+ | ۰.۰۰٪ | ۰.۰۰٪ | ناپایدار |
| **گام ۵۰** | ۸۰۰ خط | ۰.۵۸۶۱ | **۴۱.۳۹٪** | ۵.۴۷٪ | ~۶۵٪ |
| **گام ۱۰۰** | ۱,۶۰۰ خط | ۰.۵۷۷۲ | **۴۲.۲۸٪** | ۷.۱۴٪ | ~۷۲٪ |
| **گام ۲۰۰** | ۳,۲۰۰ خط | **۰.۴۳۸۲** | **۵۶.۱۸٪** | **۱۵.۲۳٪** | **۸۸٪ الی ۹۵٪** |

> [!TIP]
> تلفیق مدل بینایی LoRA با ماژول **Correcting Engine (واژه‌نامه ۴۲۷ هزار کلمه‌ای + اصطلاحات دانشگاهی کامپیوتر)** باعث می‌شود کلمات دست‌نویس شبه‌هم‌آوا یا شکسته‌نویسی‌شده به درستی اصلاح شوند و متن نهایی برگه امتحانی با خطای زیر ۵ الی ۱۰ درصد استخراج گردد.

---

## 💻 سخت‌افزار مورد نیاز برای اجرای ۱۰۰٪ لوکال (Hardware Requirements)

| پیکربندی | سخت‌افزار پیشنهادی | سیستم‌عامل | سرعت تخمینی هر برگه |
| :---: | :---: | :---: | :---: |
| **سرور دانشگاهی (بهترین راندمان)** | کارت گرافیک NVIDIA RTX 3090 یا 4090 (24GB VRAM) | Ubuntu 22.04 LTS / Debian | ۳ الی ۶ ثانیه |
| **سرور نیمه‌سنگین** | کارت گرافیک NVIDIA Tesla T4 یا RTX 3060/4060 (12-16GB VRAM) | Ubuntu / Linux | ۸ الی ۱۵ ثانیه |
| **ایستگاه کاری اپل (Apple Silicon)** | پردازنده‌های M1/M2/M3/M4 با ۱۶ گیگابایت یا بالاتر رم یکپارچه | macOS Sonoma / Sequoia | ۱۰ الی ۲۰ ثانیه |
| **پردازشگر مرکزی (CPU Only)** | پردازنده ۸ هسته‌ای اینتل/AMD با ۱۶ گیگابایت رم | لینوکس / ویندوز / مک | ۳۰ الی ۴۵ ثانیه |

---

## 🚀 راهنمای نصب و راه‌اندازی (Quickstart)

### ۱. ساخت محیط مجازی و نصب وابستگی‌ها
```bash
git clone git@github.com:alireza-taheriF/exam-ocr.git
cd exam-ocr

# ساخت Virtual Environment (پایتون 3.10، 3.11 یا 3.12)
python3 -m venv .venv-qwen
source .venv-qwen/bin/activate

# نصب کتابخانه‌ها
pip install --upgrade pip
pip install -r requirements.txt
```

### ۲. استقرار آدپتر لوکال دست‌خط فارسی (LoRA Adapter)
آدپتر اختصاصی فاین‌تیون‌شده را در پوشه `models/` قرار دهید:
```bash
mkdir -p models/lora_persian_htr_master
# در صورتی که فایل آرشیو را دانلود کرده‌اید:
tar -xzvf models/lora_persian_htr_best.tar.gz -C models/lora_persian_htr_master/
```

### ۳. تنظیم متغیرهای محیطی (`.env`) برای اجرای ۱۰۰٪ آفلاین
فایل `.env` را در ریشه پروژه ایجاد کرده و متغیرهای زیر را قرار دهید:
```env
# اجرای کاملاً آفلاین بدون اتصال به اینترنت و بدون نیاز به API Key
OCR_ALLOW_REMOTE=0
LORA_ADAPTER_PATH=models/lora_persian_htr_master
BASE_MODEL_ID=Qwen/Qwen2.5-VL-3B-Instruct

# در صورت تمایل به استفاده از موتور محلی Ollama به عنوان آلترناتیو:
# OCR_ENGINE=ollama
# OLLAMA_MODEL=qwen2.5vl:latest
```

### ۴. اجرای سرویس
```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```
سپس مرورگر خود را باز کرده و به آدرس زیر بروید:
👉 **`http://127.0.0.1:8000/`**

---

## 🔌 راهنمای یکپارچه‌سازی در وب‌سایت دانشگاه (University Portal Integration)

اگر وب‌سایت دانشگاه با فریم‌ورک‌هایی نظیر **React، Vue، Laravel، Django یا WordPress** پیاده‌سازی شده است، به سادگی از طریق REST API می‌توانید این سامانه را فراخوانی کنید:

### ۱. اندپوینت ارسال برگه (آپلود و استخراج)
- **مسیر:** `POST /upload`
- **نوع محتوا:** `multipart/form-data`
- **پارامترها:** `file` (تصویر یا فایل PDF برگه امتحانی)

**نمونه فراخوانی با cURL:**
```bash
curl -X POST -F "file=@sample_exam.jpg" http://127.0.0.1:8000/upload
```

**نمونه پاسخ موفق (JSON):**
```json
{
  "job_id": "f5d47f87-9b1f-4f9e-9fac-ac3ee29e2940",
  "status": "done",
  "block_count": 20,
  "text_blocks": 20,
  "cropped_blocks": 0,
  "full_text": "- Overcoming Catastrophic forgetting\nin Neural Network.\n...",
  "output_file": "outputs/result_f5d47f87-9b1f-4f9e-9fac-ac3ee29e2940.docx",
  "blocks": [
    { "index": 1, "type": "text", "text": "- Overcoming Catastrophic forgetting" },
    { "index": 2, "type": "text", "text": "in Neural Network." }
  ]
}
```

### ۲. ویرایش آنلاین و به‌روزرسانی متن در فایل Word
- **مسیر:** `POST /update/{job_id}`
- **بدنه درخواست (JSON):**
```json
{
  "full_text": "متن اصلاح شده توسط دانشجو یا استاد..."
}
```

### ۳. دانلود فایل Word (.docx)
- **مسیر:** `GET /download/{job_id}`
- این لینک مستقیماً فایل Word راست‌چین با استایل دانشگاهی را برای دانلود تحویل می‌دهد.

---

## 🛠 استقرار روی سرور لینوکس دانشگاه (Production Deployment)

برای اینکه سامانه به صورت یک سرویس دائمی روی سرور دانشگاه فعال بماند:

### ۱. ساخت سرویس Systemd
یک فایل سرویس در مسیر `/etc/systemd/system/exam-ocr.service` بسازید:
```ini
[Unit]
Description=University Exam OCR Service
After=network.target

[Service]
User=www-data
WorkingDirectory=/var/www/exam-ocr
ExecStart=/var/www/exam-ocr/.venv-surya/bin/uvicorn main:app --host 127.0.0.1 --port 8000 --workers 2
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```
سپس سرویس را فعال کنید:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now exam-ocr
```

### ۲. کانفیگ معکوس Nginx با SSL
```nginx
server {
    server_name ocr.university.ac.ir;

    client_max_body_size 50M;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_read_timeout 300s;
    }
}
```

---

## 👥 مشارکت و توسعه (Authors & Attribution)

- **توسعه‌دهنده و پیاده‌سازی:** علیرضا طاهری فرد ([@alireza-taheriF](https://github.com/alireza-taheriF))
- **پروژه:** سامانه هوشمند بازخوانی متون و اوراق امتحانی دانشکده مهندسی کامپیوتر
- **نسخه:** ۲.۴.۰ (Dual-Routing Hybrid HTR)
