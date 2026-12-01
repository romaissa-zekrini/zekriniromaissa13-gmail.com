import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

# إعداد واجهة التطبيق
st.set_page_config(page_title="كاشف الشذوذ الضريبي AI", layout="centered")
st.title("🔍 نظام كشف الشذوذ الضريبي بالذكاء الاصطناعي")
st.subheader("Tax Anomaly Detection - علوم مالية ومحاسبة")

# 1. إنشاء بيانات تدريبية افتراضية لمعاملات ضريبية سابقة (مبلغ المعاملة، الضريبة المصرح بها 19%)
data = {
    'المبلغ_HT':,
    'الضريبة_TVA': [19000, 28500, 38000, 22800, 34200, 47500, 24700, 32300, 0, 1000]
}
df = pd.DataFrame(data)

# 2. تدريب نموذج الذكاء الاصطناعي (Isolation Forest) لاكتشاف الشذوذ
model = IsolationForest(contamination=0.2, random_state=42)
model.fit(df[['المبلغ_HT', 'الضريبة_TVA']])

st.markdown("---")
st.write("### 📥 فحص معاملة ضريبية جديدة")

# حقول إدخال البيانات للمستخدم
company = st.text_input("اسم المؤسسة أو المورد:", "شركة الأمل للتجارة")
amount = st.number_input("مبلغ المعاملة خارج الرسم HT (دج):", min_value=0.0, value=100000.0, step=10000.0)
tax = st.number_input("مبلغ الضريبة المصرح به TVA (دج):", min_value=0.0, value=19000.0, step=1000.0)

if st.button("فحص المعاملة بالذكاء الاصطناعي"):
    # تحليل الذكاء الاصطناعي + القاعدة المحاسبية
    new_data = pd.DataFrame({'المبلغ_HT': [amount], 'الضريبة_TVA': [tax]})
    prediction = model.predict(new_data)[0] # -1 تعني شذوذ، 1 تعني عادية
    expected_tax = amount * 0.19

    if prediction == -1 or abs(tax - expected_tax) > (expected_tax * 0.05):
        st.error(f"⚠️ تنبيه: تم اكتشاف شذوذ ضريبي في معاملة ({company})!")
        st.write(f"**السبب:** الضريبة المصرح بها ({tax:,.0f} دج) غير طبيعية مقارنة بالضريبة المفترضة 19% ({expected_tax:,.0f} دج) أو حجم المعاملة شاذ.")
    else:
        st.success(f"✅ معاملة سليمة: معاملة ({company}) عادية ومطابقة للمعايير الضريبية.")

st.markdown("---")
st.write("### 📊 عينة من البيانات التي تدرب عليها النموذج:")
st.dataframe(df)
