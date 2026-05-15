# ============================================================
#  مشروع تصنيف الصور باستخدام VGG-16
#  Image Classification with VGG-16
# ============================================================
#
#  ما هو VGG-16؟
#  -------------
#  VGG-16 هو نموذج شبكة عصبية عميقة (Deep Neural Network)
#  طوّرته جامعة أكسفورد عام 2014.
#  الرقم 16 يعني أنه يحتوي على 16 طبقة بها أوزان قابلة للتدريب.
#  يُستخدم لتصنيف الصور إلى 1000 فئة مختلفة (ImageNet).
#
#  المكتبات المطلوبة - قم بتثبيتها أولاً:
#  pip install tensorflow numpy matplotlib pillow
# ============================================================

# ── 1. استيراد المكتبات ──────────────────────────────────────

import numpy as np                          # للعمليات الحسابية على المصفوفات
import matplotlib.pyplot as plt             # لرسم الصور والرسوم البيانية
from PIL import Image                       # لفتح وتحويل الصور
import os                                   # للتعامل مع الملفات والمجلدات
import urllib.request                       # لتحميل صور تجريبية من الإنترنت

import tensorflow as tf
from tensorflow.keras.applications import VGG16                        # نموذج VGG-16 الجاهز
from tensorflow.keras.applications.vgg16 import preprocess_input       # دالة معالجة الصور
from tensorflow.keras.applications.vgg16 import decode_predictions      # دالة فك تشفير النتائج
from tensorflow.keras.preprocessing import image as keras_image         # لتحميل وتحويل الصور

print("✅ تم استيراد جميع المكتبات بنجاح")
print(f"   TensorFlow version: {tf.__version__}")


# ── 2. تحميل نموذج VGG-16 ────────────────────────────────────

def load_vgg16_model():
    """
    تحميل نموذج VGG-16 مع الأوزان المدرّبة مسبقاً على ImageNet.
    
    weights='imagenet' → يعني أننا نستخدم أوزاناً تم تدريبها
    على أكثر من مليون صورة مصنّفة. هذا يوفر علينا أشهراً من التدريب!
    
    include_top=True → نستخدم الطبقات الكاملة للتصنيف
    """
    print("\n📥 جاري تحميل نموذج VGG-16...")
    print("   (قد يستغرق ذلك دقيقة عند أول تشغيل لتحميل الأوزان)")
    
    model = VGG16(weights='imagenet', include_top=True)
    
    print("✅ تم تحميل النموذج بنجاح!")
    return model


def show_model_summary(model):
    """
    عرض ملخص بنية النموذج - مفيد لفهم طبقاته
    """
    print("\n📊 ملخص بنية نموذج VGG-16:")
    print("=" * 60)
    model.summary()
    
    # عدد المعاملات الكلية
    total_params = model.count_params()
    print(f"\n   إجمالي المعاملات: {total_params:,}")
    print(f"   (هذه هي 'الذاكرة' التي تعلّمها النموذج)")


# ── 3. تحضير الصورة للنموذج ──────────────────────────────────

def prepare_image(img_path):
    """
    يستقبل النموذج الصور بحجم 224×224 بكسل فقط.
    هذه الدالة تحوّل أي صورة إلى الشكل المطلوب.
    
    الخطوات:
    1. فتح الصورة
    2. تغيير حجمها إلى 224×224
    3. تحويلها إلى مصفوفة أرقام
    4. إضافة بُعد إضافي (batch dimension)
    5. معالجتها بالطريقة التي يتوقعها VGG-16
    """
    
    # فتح الصورة وتغيير حجمها
    img = keras_image.load_img(img_path, target_size=(224, 224))
    
    # تحويل الصورة إلى مصفوفة numpy
    # الصورة الآن: (224, 224, 3) → ارتفاع × عرض × قنوات ألوان (RGB)
    img_array = keras_image.img_to_array(img)
    
    # إضافة بُعد الـ batch: (1, 224, 224, 3)
    # النموذج يتوقع معالجة "دُفعة" من الصور دفعةً واحدة
    img_array = np.expand_dims(img_array, axis=0)
    
    # تطبيق المعالجة المسبقة الخاصة بـ VGG-16
    # تحويل قيم البكسل وطرح متوسط ImageNet
    img_processed = preprocess_input(img_array)
    
    return img, img_processed


# ── 4. التصنيف وعرض النتائج ──────────────────────────────────

def classify_image(model, img_path, top_k=5):
    """
    تصنيف صورة واحدة وعرض أفضل K تصنيفات.
    
    المعاملات:
    - model: نموذج VGG-16 المحمّل
    - img_path: مسار الصورة
    - top_k: عدد أفضل التصنيفات للعرض (افتراضي: 5)
    
    الإخراج: قائمة بأفضل التصنيفات مع نسب الثقة
    """
    
    # تحضير الصورة
    original_img, processed_img = prepare_image(img_path)
    
    # التنبؤ! هنا يعمل النموذج ويحلّل الصورة
    print(f"\n🔍 جاري تحليل الصورة: {os.path.basename(img_path)}")
    predictions = model.predict(processed_img, verbose=0)
    
    # فك تشفير النتائج من أرقام إلى أسماء فئات مقروءة
    # top=top_k → نريد أفضل 5 تصنيفات
    decoded = decode_predictions(predictions, top=top_k)[0]
    
    # عرض النتائج
    print("\n📋 نتائج التصنيف:")
    print("-" * 45)
    print(f"  {'الفئة':<25} {'الثقة':>10}")
    print("-" * 45)
    
    results = []
    for i, (imagenet_id, label, score) in enumerate(decoded):
        bar = "█" * int(score * 20)          # شريط بصري للنسبة
        print(f"  {i+1}. {label:<23} {score*100:>6.2f}%  {bar}")
        results.append((label, score))
    
    print("-" * 45)
    best_label, best_score = results[0]
    print(f"\n  ✨ التصنيف الأرجح: [{best_label}] بثقة {best_score*100:.1f}%")
    
    return original_img, results


# ── 5. رسم النتائج بشكل بصري ─────────────────────────────────

def visualize_results(original_img, results, img_name="صورة"):
    """
    رسم الصورة الأصلية بجانب رسم بياني للنتائج
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#1a1a2e')
    
    # ── الجانب الأيسر: الصورة الأصلية ──
    axes[0].imshow(original_img)
    axes[0].set_title(
        f'الصورة: {img_name}',
        fontsize=13, color='white', pad=10
    )
    axes[0].axis('off')
    axes[0].set_facecolor('#16213e')
    
    # ── الجانب الأيمن: الرسم البياني ──
    labels  = [r[0].replace('_', ' ') for r in results]
    scores  = [r[1] * 100 for r in results]
    colors  = ['#e94560', '#0f3460', '#533483', '#2b2d42', '#8d99ae']
    
    bars = axes[1].barh(
        range(len(labels)), scores,
        color=colors[:len(labels)],
        edgecolor='white', linewidth=0.5,
        height=0.6
    )
    
    # إضافة قيم النسب على الأعمدة
    for bar, score in zip(bars, scores):
        axes[1].text(
            bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f'{score:.1f}%',
            va='center', ha='left',
            color='white', fontsize=10, fontweight='bold'
        )
    
    axes[1].set_yticks(range(len(labels)))
    axes[1].set_yticklabels(labels, color='white', fontsize=10)
    axes[1].set_xlabel('نسبة الثقة (%)', color='white', fontsize=11)
    axes[1].set_title('أفضل 5 تصنيفات', color='white', fontsize=13)
    axes[1].set_facecolor('#16213e')
    axes[1].tick_params(colors='white')
    axes[1].spines['bottom'].set_color('#444')
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)
    axes[1].spines['left'].set_color('#444')
    axes[1].set_xlim(0, 105)
    axes[1].invert_yaxis()
    
    plt.suptitle(
        'نتائج التصنيف باستخدام VGG-16',
        fontsize=15, color='#e94560',
        fontweight='bold', y=1.00
    )
    
    plt.tight_layout()
    
    # حفظ الصورة
    out_path = "vgg16_result.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight',
                facecolor='#1a1a2e')
    print(f"\n💾 تم حفظ الرسم في: {out_path}")
    plt.show()


# ── 6. تصنيف مجلد كامل من الصور ─────────────────────────────

def classify_folder(model, folder_path, extensions=('.jpg', '.jpeg', '.png', '.bmp')):
    """
    تصنيف جميع الصور في مجلد دفعةً واحدة.
    
    المعاملات:
    - model: النموذج المحمّل
    - folder_path: مسار المجلد
    - extensions: امتدادات الصور المقبولة
    """
    
    # البحث عن جميع ملفات الصور في المجلد
    image_files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith(extensions)
    ]
    
    if not image_files:
        print(f"⚠️  لم يتم العثور على صور في المجلد: {folder_path}")
        return
    
    print(f"\n📁 تم العثور على {len(image_files)} صورة في المجلد")
    print("=" * 60)
    
    all_results = {}
    
    for img_file in image_files:
        img_path = os.path.join(folder_path, img_file)
        try:
            _, results = classify_image(model, img_path, top_k=3)
            all_results[img_file] = results[0]  # أفضل تصنيف فقط
        except Exception as e:
            print(f"  ❌ خطأ في معالجة {img_file}: {e}")
    
    # ملخص النتائج
    print("\n\n📊 ملخص النتائج:")
    print("=" * 60)
    print(f"  {'اسم الصورة':<30} {'التصنيف':<20} {'الثقة':>8}")
    print("-" * 60)
    for img_name, (label, score) in all_results.items():
        print(f"  {img_name:<30} {label:<20} {score*100:>6.1f}%")
    
    return all_results


# ── 7. تحميل صورة تجريبية من الإنترنت ───────────────────────

def download_sample_image(url, save_path="sample_image.jpg"):
    """
    تحميل صورة تجريبية لاختبار النموذج
    """
    print(f"\n📥 جاري تحميل صورة تجريبية...")
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            with open(save_path, 'wb') as f:
                f.write(response.read())
        print(f"✅ تم حفظ الصورة في: {save_path}")
        return save_path
    except Exception as e:
        print(f"⚠️  تعذّر التحميل: {e}")
        return None


# ── 8. إنشاء صورة تجريبية محلية ─────────────────────────────

def create_test_image(save_path="test_image.jpg"):
    """
    إنشاء صورة تجريبية بسيطة عند عدم توفر اتصال بالإنترنت.
    نستخدم صورة عشوائية من numpy كمثال.
    """
    print("\n🎨 إنشاء صورة تجريبية محلية...")
    
    # إنشاء صورة ذات أنماط بصرية (مثل لون سماء)
    img_array = np.zeros((300, 400, 3), dtype=np.uint8)
    
    # خلفية زرقاء (سماء)
    img_array[:200, :, 0] = 100
    img_array[:200, :, 1] = 149
    img_array[:200, :, 2] = 237
    
    # أرض خضراء
    img_array[200:, :, 0] = 34
    img_array[200:, :, 1] = 139
    img_array[200:, :, 2] = 34
    
    img = Image.fromarray(img_array)
    img.save(save_path)
    print(f"✅ تم إنشاء الصورة في: {save_path}")
    return save_path


# ── 9. البرنامج الرئيسي ──────────────────────────────────────

def main():
    print("=" * 60)
    print("   🤖 مشروع تصنيف الصور باستخدام VGG-16")
    print("=" * 60)
    
    # الخطوة 1: تحميل النموذج
    model = load_vgg16_model()
    
    # الخطوة 2: عرض ملخص النموذج (اختياري - قد يكون طويلاً)
    show_summary = input("\n هل تريد عرض ملخص بنية النموذج؟ (y/n): ").strip().lower()
    if show_summary == 'y':
        show_model_summary(model)
    
    # الخطوة 3: تصنيف صورة
    print("\n" + "=" * 60)
    print("   اختر مصدر الصورة:")
    print("   1. أدخل مسار صورة من جهازك")
    print("   2. استخدام صورة تجريبية (تُنشأ تلقائياً)")
    print("   3. تصنيف مجلد كامل من الصور")
    print("=" * 60)
    
    choice = input("\nاختيارك (1/2/3): ").strip()
    
    if choice == '1':
        img_path = input("أدخل مسار الصورة: ").strip().strip('"')
        if not os.path.exists(img_path):
            print(f"❌ الملف غير موجود: {img_path}")
            return
        
        original_img, results = classify_image(model, img_path)
        visualize_results(original_img, results, os.path.basename(img_path))
    
    elif choice == '2':
        # إنشاء صورة تجريبية محلياً
        img_path = create_test_image("test_landscape.jpg")
        original_img, results = classify_image(model, img_path)
        visualize_results(original_img, results, "صورة تجريبية")
    
    elif choice == '3':
        folder = input("أدخل مسار المجلد: ").strip().strip('"')
        if not os.path.isdir(folder):
            print(f"❌ المجلد غير موجود: {folder}")
            return
        classify_folder(model, folder)
    
    else:
        print("❌ خيار غير صحيح")
        return
    
    print("\n✅ انتهى البرنامج بنجاح!")


# ── نقطة الدخول ──────────────────────────────────────────────
if __name__ == "__main__":
    main()