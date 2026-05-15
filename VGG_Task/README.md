# مشروع تصنيف الصور باستخدام VGG-16
## Image Classification with VGG-16

---

## 📋 المتطلبات

### تثبيت المكتبات
```bash
pip install tensorflow numpy matplotlib pillow
```

### إصدارات مُختبرة
| المكتبة      | الإصدار الموصى به |
|--------------|-------------------|
| tensorflow   | >= 2.10           |
| numpy        | >= 1.21           |
| matplotlib   | >= 3.5            |
| pillow       | >= 9.0            |

---

## 🚀 طريقة التشغيل

```bash
python vgg16_image_classification.py
```

---

## 🗂️ هيكل المشروع

```
مشروع VGG-16/
│
├── vgg16_image_classification.py   ← الكود الرئيسي
├── requirements.txt                ← المكتبات المطلوبة
├── README.md                       ← هذا الملف
│
└── (يُنشأ تلقائياً عند التشغيل)
    ├── test_landscape.jpg          ← صورة تجريبية
    └── vgg16_result.png            ← نتائج التصنيف
```

---

## 🧠 ما هو VGG-16؟

```
صورة الإدخال (224×224×3)
        │
   ┌────▼────┐
   │ Block 1  │  طبقتا Convolution + MaxPooling
   │64 فلتر  │
   └────┬────┘
        │
   ┌────▼────┐
   │ Block 2  │  طبقتا Convolution + MaxPooling
   │128 فلتر │
   └────┬────┘
        │
   ┌────▼────┐
   │ Block 3  │  3 طبقات Convolution + MaxPooling
   │256 فلتر │
   └────┬────┘
        │
   ┌────▼────┐
   │ Block 4  │  3 طبقات Convolution + MaxPooling
   │512 فلتر │
   └────┬────┘
        │
   ┌────▼────┐
   │ Block 5  │  3 طبقات Convolution + MaxPooling
   │512 فلتر │
   └────┬────┘
        │
   ┌────▼────┐
   │Flatten  │  تحويل المصفوفة إلى متجه
   └────┬────┘
        │
   ┌────▼────┐
   │  FC 4096│  طبقة متصلة بالكامل
   └────┬────┘
        │
   ┌────▼────┐
   │  FC 4096│  طبقة متصلة بالكامل
   └────┬────┘
        │
   ┌────▼────┐
   │ Softmax │  1000 فئة → نسب احتمالية
   └─────────┘
```

---

## 📌 وظائف البرنامج

| الدالة | الوصف |
|--------|-------|
| `load_vgg16_model()` | تحميل النموذج مع أوزان ImageNet |
| `prepare_image(path)` | تحويل الصورة إلى الصيغة المطلوبة |
| `classify_image(model, path)` | تصنيف صورة واحدة |
| `visualize_results(img, results)` | رسم النتائج بيانياً |
| `classify_folder(model, folder)` | تصنيف مجلد كامل |

---

## 💡 أمثلة الاستخدام

### تصنيف صورة واحدة
```python
from vgg16_image_classification import load_vgg16_model, classify_image, visualize_results

model = load_vgg16_model()
img, results = classify_image(model, "my_photo.jpg")
visualize_results(img, results)
```

### تصنيف مجلد
```python
from vgg16_image_classification import load_vgg16_model, classify_folder

model = load_vgg16_model()
classify_folder(model, "./my_images/")
```

---

## ⚙️ الفئات المدعومة

النموذج يدعم **1000 فئة** من ImageNet، تشمل:
- 🐶 الحيوانات (كلاب، قطط، طيور، ...)
- 🚗 المركبات (سيارات، طائرات، قوارب، ...)
- 🌿 النباتات والأشجار
- 🏠 المباني والأثاث
- 🍎 الطعام والفواكه
- وأكثر بكثير...

---

## ❓ الأسئلة الشائعة

**س: لماذا أول تشغيل بطيء؟**
ج: يقوم بتحميل ملف الأوزان (~500 ميغابايت) من الإنترنت مرة واحدة فقط.

**س: هل يعمل بدون GPU؟**
ج: نعم، لكن التصنيف يكون أبطأ قليلاً على CPU.

**س: كيف أُدرّب النموذج على فئات خاصة بي؟**
ج: استخدم أسلوب Transfer Learning (Fine-tuning) - يمكن توسعة المشروع لذلك.
