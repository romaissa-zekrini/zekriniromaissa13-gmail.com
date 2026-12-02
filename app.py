
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import plotly.express as px

st.set_page_config(page_title="نظام كشف التلاعب الضريبي AI", page_icon="📊", layout="wide")

st.title("📊 نظام الذكاء الاصطناعي لكشف التلاعب والشذوذ الضريبي")
st.markdown("**إعداد: طالبة علوم مالية ومُحاسبة** | أداة مساعدة للتدقيق الجبائي باستخدام خوارزمية *Isolation Forest*")
st.divider()

st.sidebar.header("⚙️ إعدادات الفحص")
data_source = st.sidebar.radio(
    "اختر مصدر البيانات المحاسبية:",
    ["استخدام بيانات تجريبية جاهزة (للعرض)", "رفع ملف بيانات (CSV أو Excel)"]
)

contamination = st.sidebar.slider("حساسية كشف التلاعب (نسبة الشذوذ المتوقعة):", 0.01, 0.20, 0.05, 0.01)

def load_sample_data():
    np.random.seed(42)
    n_samples = 100
    revenue = np.random.normal(5000000, 1500000, n_samples)
    expenses = revenue * np.random.uniform(0.60, 0.75, n_samples)
    declared_tax = (revenue - expenses) * 0.19
    
    df = pd.DataFrame({
        'اسم_الشركة': [f"شركة_{i+1}" for i in range(n_samples)],
        'رقم_الأعمال': np.round(revenue, 2),
        'النفقات_المصرحة': np.round(expenses, 2),
        'الضريبة_المصرحة': np.round(declared_tax, 2)
    })
    
    df.loc[5, ['النفقات_المصرحة', 'الضريبة_المصرحة']] = [df.loc[5, 'رقم_الأعمال'] * 0.98, 5000]
    df.loc[15, ['رقم_الأعمال', 'الضريبة_المصرحة']] = [9500000, 12000]
    df.loc[25, ['النفقات_المصرحة', 'الضريبة_المصرحة']] = [df.loc[25, 'رقم_الأعمال'] * 1.15, 0]
    df.loc[40, ['رقم_الأعمال', 'الضريبة_المصرحة']] = [8000000, 20000]
    df.loc[75, ['النفقات_المصرحة', 'الضريبة_المصرحة']] = [df.loc[75, 'رقم_الأعمال'] * 0.95, 3000]
    return df

df = None
if data_source == "استخدام بيانات تجريبية جاهزة (للعرض)":
    df = load_sample_data()
else:
    uploaded_file = st.sidebar.file_uploader("ارفع ملف (يجب أن يحتوي على: رقم_الأعمال، النفقات_المصرحة، الضريبة_المصرحة)", type=["csv", "xlsx"])
    if uploaded_file is not None:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

if df is not None:
    df['هامش_الربح_%'] = np.round(((df['رقم_الأعمال'] - df['النفقات_المصرحة']) / df['رقم_الأعمال']) * 100, 2)
    df['نسبة_الضريبة_للأعمال_%'] = np.round((df['الضريبة_المصرحة'] / df['رقم_الأعمال']) * 100, 2)

    features = ['رقم_الأعمال', 'النفقات_المصرحة', 'الضريبة_المصرحة', 'هامش_الربح_%']
    model = IsolationForest(contamination=contamination, random_state=42)
    df['التصنيف'] = model.fit_predict(df[features])
    df['الحالة'] = df['التصنيف'].map({1: 'سليم 🟢', -1: 'مشبوه (تلاعب محتمل) 🔴'})

    def explain_anomaly(row):
        if row['التصنيف'] == 1:
            return "تصريح متوافق مع المؤشرات القطاعية"
        reasons = []
        if row['هامش_الربح_%'] < 5:
            reasons.append("تضخيم غير مبرر للنفقات / هامش ربح شبه منعدم")
        if row['نسبة_الضريبة_للأعمال_%'] < 1:
            reasons.append("انخفاض حاد في الضريبة مقارنة برقم الأعمال")
        if row['النفقات_المصرحة'] > row['رقم_الأعمال']:
            reasons.append("تصريح بخسارة مع رقم أعمال مرتفع")
        return " + ".join(reasons) if reasons else "انحراف إحصائي في النسب المالية"

    df['التفسير_المحاسبي'] = df.apply(explain_anomaly, axis=1)

    total_companies = len(df)
    anomalies_df = df[df['التصنيف'] == -1]
    num_anomalies = len(anomalies_df)

    col1, col2, col3 = st.columns(3)
    col1.metric("إجمالي الملفات المفحوصة", f"{total_companies} ملف")
    col2.metric("الحالات السليمة", f"{total_companies - num_anomalies} ملف")
    col3.metric("حالات التلاعب المكتشفة 🚨", f"{num_anomalies} حالة", delta=f"{round((num_anomalies/total_companies)*100, 1)}%", delta_color="inverse")

    st.divider()

    st.subheader("📈 التحليل البصري للتصريحات الضريبية")
    fig = px.scatter(
        df, 
        x='رقم_الأعمال', 
        y='الضريبة_المصرحة', 
        color='الحالة',
        hover_data=['اسم_الشركة', 'هامش_الربح_%', 'التفسير_المحاسبي'],
        color_discrete_map={'سليم 🟢': '#00CC96', 'مشبوه (تلاعب محتمل) 🔴': '#EF553B'},
        title="العلاقة بين رقم الأعمال والضريبة المصرح بها (النقاط الحمراء تمثل الشذوذ)"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🚨 قائمة الملفات المشبوهة المستهدفة للتدقيق الجبائي")
    if num_anomalies > 0:
        st.dataframe(anomalies_df[['اسم_الشركة', 'رقم_الأعمال', 'النفقات_المصرحة', 'الضريبة_المصرحة', 'هامش_الربح_%', 'التفسير_المحاسبي']], use_container_width=True)
        
        csv = anomalies_df.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            label="📥 تحميل تقرير الحالات المشبوهة (CSV)",
            data=csv,
            file_name='تقرير_التدقيق_الضريبي.csv',
            mime='text/csv',
        )
    else:
        st.success("لم يتم اكتشاف أي حالات تلاعب وفق الحساسية المحددة.")

    st.divider()
    st.subheader("🔍 فحص سريع لتصريح ضريبي فردي")
    with st.form("manual_check"):
        c1, c2, c3 = st.columns(3)
        in_rev = c1.number_input("رقم الأعمال (دج)", min_value=1000.0, value=5000000.0)
        in_exp = c2.number_input("النفقات المصرحة (دج)", min_value=0.0, value=4800000.0)
        in_tax = c3.number_input("الضريبة المصرحة (دج)", min_value=0.0, value=10000.0)
        submitted = st.form_submit_button("فحص التصريح الآن")
        
        if submitted:
            margin = ((in_rev - in_exp) / in_rev) * 100
            pred = model.predict([[in_rev, in_exp, in_tax, margin]])[0]
            if pred == -1:
                st.error(f"⚠️ **تنبيه تلاعب محتمل!** هامش الربح هو {margin:.1f}% فقط، والضريبة منخفضة جداً مقارنة برقم الأعمال.")
            else:
                st.success(f"✅ **التصريح سليم منطقياً.** هامش الربح ({margin:.1f}%) يتماشى مع المعايير.")
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import plotly.express as px

st.set_page_config(page_title="نظام كشف التلاعب الضريبي AI", page_icon="📊", layout="wide")

st.title("📊 نظام الذكاء الاصطناعي لكشف التلاعب والشذوذ الضريبي")
st.markdown("**إعداد: طالبة علوم مالية ومُحاسبة** | أداة مساعدة للتدقيق الجبائي باستخدام خوارزمية *Isolation Forest*")
st.divider()

st.sidebar.header("⚙️ إعدادات الفحص")
data_source = st.sidebar.radio(
    "اختر مصدر البيانات المحاسبية:",
    ["استخدام بيانات تجريبية جاهزة (للعرض)", "رفع ملف بيانات (CSV أو Excel)"]
)

contamination = st.sidebar.slider("حساسية كشف التلاعب (نسبة الشذوذ المتوقعة):", 0.01, 0.20, 0.05, 0.01)

def load_sample_data():
    np.random.seed(42)
    n_samples = 100
    revenue = np.random.normal(5000000, 1500000, n_samples)
    expenses = revenue * np.random.uniform(0.60, 0.75, n_samples)
    declared_tax = (revenue - expenses) * 0.19
    
    df = pd.DataFrame({
        'اسم_الشركة': [f"شركة_{i+1}" for i in range(n_samples)],
        'رقم_الأعمال': np.round(revenue, 2),
        'النفقات_المصرحة': np.round(expenses, 2),
        'الضريبة_المصرحة': np.round(declared_tax, 2)
    })
    
    df.loc[5, ['النفقات_المصرحة', 'الضريبة_المصرحة']] = [df.loc[5, 'رقم_الأعمال'] * 0.98, 5000]
    df.loc[15, ['رقم_الأعمال', 'الضريبة_المصرحة']] = [9500000, 12000]
    df.loc[25, ['النفقات_المصرحة', 'الضريبة_المصرحة']] = [df.loc[25, 'رقم_الأعمال'] * 1.15, 0]
    df.loc[40, ['رقم_الأعمال', 'الضريبة_المصرحة']] = [8000000, 20000]
    df.loc[75, ['النفقات_المصرحة', 'الضريبة_المصرحة']] = [df.loc[75, 'رقم_الأعمال'] * 0.95, 3000]
    return df

df = None
if data_source == "استخدام بيانات تجريبية جاهزة (للعرض)":
    df = load_sample_data()
else:
    uploaded_file = st.sidebar.file_uploader("ارفع ملف (يجب أن يحتوي على: رقم_الأعمال، النفقات_المصرحة، الضريبة_المصرحة)", type=["csv", "xlsx"])
    if uploaded_file is not None:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

if df is not None:
    df['هامش_الربح_%'] = np.round(((df['رقم_الأعمال'] - df['النفقات_المصرحة']) / df['رقم_الأعمال']) * 100, 2)
    df['نسبة_الضريبة_للأعمال_%'] = np.round((df['الضريبة_المصرحة'] / df['رقم_الأعمال']) * 100, 2)

    features = ['رقم_الأعمال', 'النفقات_المصرحة', 'الضريبة_المصرحة', 'هامش_الربح_%']
    model = IsolationForest(contamination=contamination, random_state=42)
    df['التصنيف'] = model.fit_predict(df[features])
    df['الحالة'] = df['التصنيف'].map({1: 'سليم 🟢', -1: 'مشبوه (تلاعب محتمل) 🔴'})

    def explain_anomaly(row):
        if row['التصنيف'] == 1:
            return "تصريح متوافق مع المؤشرات القطاعية"
        reasons = []
        if row['هامش_الربح_%'] < 5:
            reasons.append("تضخيم غير مبرر للنفقات / هامش ربح شبه منعدم")
        if row['نسبة_الضريبة_للأعمال_%'] < 1:
            reasons.append("انخفاض حاد في الضريبة مقارنة برقم الأعمال")
        if row['النفقات_المصرحة'] > row['رقم_الأعمال']:
            reasons.append("تصريح بخسارة مع رقم أعمال مرتفع")
        return " + ".join(reasons) if reasons else "انحراف إحصائي في النسب المالية"

    df['التفسير_المحاسبي'] = df.apply(explain_anomaly, axis=1)

    total_companies = len(df)
    anomalies_df = df[df['التصنيف'] == -1]
    num_anomalies = len(anomalies_df)

    col1, col2, col3 = st.columns(3)
    col1.metric("إجمالي الملفات المفحوصة", f"{total_companies} ملف")
    col2.metric("الحالات السليمة", f"{total_companies - num_anomalies} ملف")
    col3.metric("حالات التلاعب المكتشفة 🚨", f"{num_anomalies} حالة", delta=f"{round((num_anomalies/total_companies)*100, 1)}%", delta_color="inverse")

    st.divider()

    st.subheader("📈 التحليل البصري للتصريحات الضريبية")
    fig = px.scatter(
        df, 
        x='رقم_الأعمال', 
        y='الضريبة_المصرحة', 
        color='الحالة',
        hover_data=['اسم_الشركة', 'هامش_الربح_%', 'التفسير_المحاسبي'],
        color_discrete_map={'سليم 🟢': '#00CC96', 'مشبوه (تلاعب محتمل) 🔴': '#EF553B'},
        title="العلاقة بين رقم الأعمال والضريبة المصرح بها (النقاط الحمراء تمثل الشذوذ)"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🚨 قائمة الملفات المشبوهة المستهدفة للتدقيق الجبائي")
    if num_anomalies > 0:
        st.dataframe(anomalies_df[['اسم_الشركة', 'رقم_الأعمال', 'النفقات_المصرحة', 'الضريبة_المصرحة', 'هامش_الربح_%', 'التفسير_المحاسبي']], use_container_width=True)
        
        csv = anomalies_df.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            label="📥 تحميل تقرير الحالات المشبوهة (CSV)",
            data=csv,
            file_name='تقرير_التدقيق_الضريبي.csv',
            mime='text/csv',
        )
    else:
        st.success("لم يتم اكتشاف أي حالات تلاعب وفق الحساسية المحددة.")

    st.divider()
    st.subheader("🔍 فحص سريع لتصريح ضريبي فردي")
    with st.form("manual_check"):
        c1, c2, c3 = st.columns(3)
        in_rev = c1.number_input("رقم الأعمال (دج)", min_value=1000.0, value=5000000.0)
        in_exp = c2.number_input("النفقات المصرحة (دج)", min_value=0.0, value=4800000.0)
        in_tax = c3.number_input("الضريبة المصرحة (دج)", min_value=0.0, value=10000.0)
        submitted = st.form_submit_button("فحص التصريح الآن")
        
        if submitted:
            margin = ((in_rev - in_exp) / in_rev) * 100
            pred = model.predict([[in_rev, in_exp, in_tax, margin]])[0]
            if pred == -1:
                st.error(f"⚠️ **تنبيه تلاعب محتمل!** هامش الربح هو {margin:.1f}% فقط، والضريبة منخفضة جداً مقارنة برقم الأعمال.")
            else:
                st.success(f"✅ **التصريح سليم منطقياً.** هامش الربح ({margin:.1f}%) يتماشى مع المعايير.")
