# دليل التشغيل - TriageAI (مجلد واحد جاهز)

## 1) الفكرة
كل المشروع في **مجلد واحد**: الكود والبيانات والموديل والواجهة والتقارير والاختبارات. ما فيش حاجة بتتنسخ من مكان تاني. التطبيق (Streamlit) بيشتغل على **الموديل الحقيقي** مش على الـ Mock.

## 2) شكل المجلد (وإيه اللي ما تلمسوش)
```
TriageAI/
├── README.md                  نظرة عامة
├── SETUP_GUIDE_AR.md          الدليل ده
├── requirements.txt           المكتبات (Python 3.11 أو أحدث)
├── Start_TriageAI.bat         تشغيل التطبيق بضغطة (Windows)   |  start_app.sh (Mac/Linux)
├── config/routing_config.json الـ Threshold = 0.69 + تاريخ القرارات   <- ما تعدّلوش بعد التقييم النهائي
├── data/                      train.csv + val.csv + test.csv + ملفات التشابه   <- ما تعدّلوش ولا تعيدوا توليدهم
├── artifacts/
│   ├── final_model.joblib     الموديل النهائي المعاير (اللي التطبيق بيحمّله)
│   ├── label_classes.json     ترتيب الأقسام العشرة (ثابت)
│   └── candidates/            المرشحين من المرحلة 3
├── app/
│   ├── app.py                 الواجهة (تصميم سما)
│   ├── predictor.py           الوصلة بين الواجهة والموديل
│   ├── examples.json          أمثلة من Validation (مش Test)
│   └── styles.css, dark.css   الألوان
├── src/triageai/              كود المشروع (pipeline, calibration, routing, inference ...)
├── tests/                     الاختبارات
├── notebooks/                 01 البيانات | 03 مقارنة الموديلات | 04 التقييم والتوجيه | 05 التحليل التجاري
├── reports/                   كل الجداول والرسومات
├── docs/                      البروتوكول والملاحق وحدود البيانات (التوثيق)
└── run_*.py, scripts/         سكريبتات إعادة بناء النتائج (اختياري)
```

## 3) التشغيل بالترتيب (Windows)
1. فك ضغط `TriageAI_final_project.zip` في أي مكان (مثلًا `D:\TriageAI`). ما تغيّرش أسماء الفولدرات.
2. تأكد إن عندك **Python 3.11 أو 3.12**: افتح CMD واكتب `python --version`.
3. افتح CMD **جوه مجلد TriageAI** (اكتب `cd D:\TriageAI`).
4. إنشاء بيئة وتثبيت المكتبات (مرة واحدة):
   ```
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install -r requirements.txt
   python -m pip install -e .
   ```
5. شغّل الاختبارات (لازم تنجح كلها):
   ```
   python -m pytest
   ```
6. شغّل التطبيق:
   ```
   python -m streamlit run app/app.py
   ```
   أو اضغط دبل كليك على `Start_TriageAI.bat` (بيعمل الخطوات 4 و6 لوحده).
   المتصفح بيفتح على `http://localhost:8501`.

على Mac/Linux: `./start_app.sh`.

## 4) تجربة التطبيق يدويًا (5 دقايق)
- افتح "Demo lab" واختار Validation example وادوس Load example ثم Submit: لازم يظهر القسم والثقة والحالة (AUTO أو REVIEW) وأعلى قسمين.
- جرّب Subject بس، وBody بس: لازم يتقبّلوا.
- سيب الحقلين فاضيين: لازم تظهر رسالة طلب إدخال.
- اكتب نص عربي: لازم تظهر رسالة إن العربي مش مدعوم.
- جرّب الـ Dark theme.
- (اختياري) غيّر `threshold` مؤقتًا في `config/routing_config.json` لـ 0.99 وأعد تشغيل التطبيق: كل التذاكر تبقى REVIEW. **رجّعه 0.69 بعد التجربة.**

## 5) لو سما عندها نسختها القديمة (الـ Mock)
خلاص مش محتاجة تدمج حاجة بإيدها: الدمج اتعمل. تاخد مجلد `app/` كامل من هنا. ما تنسخش `mock_predictor.py` ولا `label_classes.json` ولا `routing_config.json` من نسختها (الحقيقية موجودة في `artifacts/` و`config/`). لو عايزة تعدّل التصميم، عدّل `styles.css` و`app.py` فقط، ومنطق الموديل كله في `predictor.py`.

## 6) التقييم النهائي على Test (مرة واحدة فقط)
بعد ما كل حاجة تتثبّت (الموديل والمعايرة والـ Threshold 0.69):
```
python run_final_test.py --confirm-freeze
```
- بيرفض يشتغل من غير `--confirm-freeze`، وبيرفض يشتغل تاني (ملف `artifacts/FINAL_TEST_DONE.lock`).
- بيكتب النتايج في `reports/final_test/` وفي `config/routing_config.json` (`test_metrics`).
- **ما تعدّلوش أي حاجة بعده**، حتى لو الخطأ طلع أكبر من 5%: النتيجة بتتعرض زي ما هي.

## 7) أخطاء شائعة
| الرسالة | الحل |
|---|---|
| `ModuleNotFoundError: triageai` | نفّذ `python -m pip install -e .` جوه مجلد المشروع |
| `Model file not found` | تأكد إن `artifacts/final_model.joblib` موجود وإنك فاتح الـ Terminal في مجلد المشروع |
| تحذير إصدار scikit-learn / فشل تحميل الموديل | ثبّت `scikit-learn==1.9.1` و`numpy>=2` (Python 3.11+). لو مش ممكن: `python run_phase4.py` يعيد بناء الموديل بإصدارك (حوالي 10 دقايق) |
| `streamlit: command not found` | استخدم `python -m streamlit run app/app.py` بعد تفعيل `.venv` |
| الاختبارات `test_performance` أو `test_app_smoke` اتخطّت | معناها إن الموديل مش موجود: تأكد من `artifacts/final_model.joblib` |

## 8) القرار الحالي وأين التوثيق
- Threshold = **0.69** (الموديل v2، اتحدد على الـ Validation بس، الـ Test لسه مقفول): `docs/phase4_protocol_addendum_v4.md`.
- على Validation (كل التذاكر): 376 تذكرة بتتوجّه تلقائيًا من 2,450 (Coverage 15.3%)، الخطأ حوالي 4.3% (فترة ثقة 2.6% لـ 6.8%). على التذاكر الجديدة (مالهاش شبيه في Train) الخطأ حوالي 10.7%: ده لازم يتكتب في التقرير.
- البروتوكول الأصلي وملحق التحليل التجاري: `docs/phase4_protocol.md` و`docs/phase4_protocol_addendum_v2.md`. التقرير التجاري: `reports/phase4_business/BUSINESS_REPORT.md`.

## 9) إعادة بناء النتائج (اختياري، بالترتيب)
```
python run_feature_experiments.py --data-dir data --reports-dir reports
python run_model_comparison.py --grid large --data-dir data --reports-dir reports --artifacts-dir artifacts
python scripts/build_phase3_artifacts.py --results reports/model_comparison.csv --data-dir data --reports-dir reports --artifacts-dir artifacts
python run_phase4.py --data-dir data --artifacts-dir artifacts --reports-dir reports/phase4 --config config/routing_config.json
python scripts/apply_threshold_decision.py --threshold 0.69 --decision-doc docs/phase4_protocol_addendum_v4.md --reason "owner decision"
```
**تحذير:** `run_phase4.py` بيرجّع الـ Threshold للقاعدة الأصلية (0.78)؛ بعده لازم تشغّل أمر `apply_threshold_decision.py` تاني. ومش محتاجين الأوامر دي لو مش هتغيّروا حاجة.
