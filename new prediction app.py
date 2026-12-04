import numpy as np
import pickle
import streamlit as st
import scikit-learn

# Loading the saved models (using relative paths for portability)
diabetes_loaded_model = pickle.load(open('diabetes_trained_model.sav', 'rb'))
heart_loaded_model = pickle.load(open('heart_trained_model.sav', 'rb'))
bc_loaded_model = pickle.load(open('breast_cancer_pipeline_model.sav', 'rb'))
ckd_loaded_model = pickle.load(open('ckd_pipeline_model.sav', 'rb'))  
liver_loaded_model = pickle.load(open('liver_pipeline_model.sav', 'rb'))


def diabetes_prediction(input_data):
  try:
    float_input_data = [float(x) for x in input_data]
  except ValueError:
    return 'Please enter valid numerical values for all fields.'

  input_data_as_numpy_array = np.asarray(float_input_data)
  input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

  prediction = diabetes_loaded_model.predict(input_data_reshaped)

  if prediction[0] == 0:
    return 'The person is not diabetic'
  else:
    return 'The person is diabetic'


def heart_disease_prediction(input_data):
  try:
    float_input_data = [float(x) for x in input_data]
  except ValueError:
    return 'Please enter valid numerical values for all fields.'

  input_data_as_numpy_array = np.asarray(float_input_data)
  input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

  prediction = heart_loaded_model.predict(input_data_reshaped)

  if prediction[0] == 0:
    return 'The person is not at risk of heart disease'
  else:
    return 'The person is at risk of heart disease'


def breast_cancer_prediction(input_data):
  try:
    float_input_data = [float(x) for x in input_data]
  except ValueError:
    return 'Please enter valid numerical values for all fields.'

  input_data_as_numpy_array = np.asarray(float_input_data)
  input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

  prediction = bc_loaded_model.predict(input_data_reshaped)

  if prediction[0] == 0:
    return 'The breast mass is classified as Benign (Non-Cancerous)'
  else:
    return 'The breast mass is classified as Malignant (Cancerous)'


def ckd_prediction(input_data):
  try:
    float_input_data = [float(x) for x in input_data]
  except ValueError:
    return 'Please enter valid numerical values for all fields.'

  input_data_as_numpy_array = np.asarray(float_input_data)
  input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

  prediction = ckd_loaded_model.predict(input_data_reshaped)

  if prediction[0] == 0:
    return 'The person does not have Chronic Kidney Disease'
  else:
    return 'The person is diagnosed with Chronic Kidney Disease'


def liver_disease_prediction(input_data):
  try:
    float_input_data = [float(x) for x in input_data]
  except ValueError:
    return 'Please enter valid numerical values for all fields.'

  input_data_as_numpy_array = np.asarray(float_input_data)
  input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

  prediction = liver_loaded_model.predict(input_data_reshaped)

  if prediction[0] == 0:
    return 'The person is healthy (No Liver Disease detected)'
  else:
    return 'The person shows signs of Liver Disease'


def main():
  st.title('Multiple Disease Prediction System')

  selected = st.selectbox(
      'Select Disease Prediction Model',
      [
          '--Select an Option--',
          'Diabetes Prediction',
          'Heart Disease Prediction',
          'Breast Cancer Prediction',
          'Chronic Kidney Disease Prediction',
          'Liver Disease Prediction',
      ],
  )

  st.markdown('---')

  if selected == 'Diabetes Prediction':
    st.subheader('Welcome to Diabetes Diagnosis')

    col1, col2 = st.columns(2)
    with col1:
      Pregnancies = st.text_input('Number of Pregnancies')
      Glucose = st.text_input('Glucose Level')
      BloodPressure = st.text_input('Blood Pressure value')
      SkinThickness = st.text_input('Skin Thickness value')
    with col2:
      Insulin = st.text_input('Insulin Level')
      BMI = st.text_input('BMI value')
      DiabetesPedigreeFunction = st.text_input(
          'Diabetes Pedigree Function value'
      )
      Age = st.text_input('Age of the Person')

    diagnosis = ''
    if st.button('Diabetes Test Result'):
      diagnosis = diabetes_prediction([
          Pregnancies,
          Glucose,
          BloodPressure,
          SkinThickness,
          Insulin,
          BMI,
          DiabetesPedigreeFunction,
          Age,
      ])

    st.success(diagnosis)

  elif selected == 'Heart Disease Prediction':
    st.subheader('Welcome to Heart Disease Diagnosis')

    col1, col2, col3 = st.columns(3)
    with col1:
      Age_hd = st.text_input('Age')
      sex_text = st.selectbox('Sex', ['--Select--', 'Female', 'Male'])
      Sex = 1 if sex_text == 'Male' else 0
      CP = st.text_input('Chest Pain types (0-3)')
      Trestbps = st.text_input('Resting Blood Pressure')
      Chol = st.text_input('Serum Cholestoral in mg/dl')
    with col2:
      fbs_text = st.selectbox(
          'Fasting Blood Sugar > 120', ['--Select--', 'Yes', 'No']
      )
      Fbs = 1 if fbs_text == 'Yes' else 0
      Restecg = st.text_input('Resting ECG results (0-2)')
      Thalach = st.text_input('Maximum Heart Rate achieved')
      exang_text = st.selectbox(
          'Exercise Induced Angina', ['--Select--', 'Yes', 'No']
      )
      Exang = 1 if exang_text == 'Yes' else 0
    with col3:
      Oldpeak = st.text_input('ST depression induced by exercise')
      Slope = st.text_input('Slope of peak exercise ST segment (0-2)')
      Ca = st.text_input('Number of major vessels (0-3) colored')
      thal_text = st.selectbox(
          'Thalassemia',
          ['--Select--', 'Normal', 'Fixed Defect', 'Reversible Defect'],
      )
      Thal = (
          1
          if thal_text == 'Fixed Defect'
          else (2 if thal_text == 'Reversible Defect' else 0)
      )

    heart_diagnosis = ''
    if st.button('Heart Disease Test Result'):
      heart_diagnosis = heart_disease_prediction([
          Age_hd,
          Sex,
          CP,
          Trestbps,
          Chol,
          Fbs,
          Restecg,
          Thalach,
          Exang,
          Oldpeak,
          Slope,
          Ca,
          Thal,
      ])

    st.success(heart_diagnosis)

  elif selected == 'Breast Cancer Prediction':
    st.subheader('Welcome to Breast Cancer Diagnosis (Key Metrics)')
    st.markdown(
        'Enter the most critical tumor measurements and cellular characteristics'
        ' below:'
    )

    col1, col2 = st.columns(2)
    with col1:
      area_worst = st.text_input('Area Worst')
      concave_points_worst = st.text_input('Concave Points Worst')
      concave_points_mean = st.text_input('Concave Points Mean')
      radius_worst = st.text_input('Radius Worst')
    with col2:
      perimeter_worst = st.text_input('Perimeter Worst')
      perimeter_mean = st.text_input('Perimeter Mean')
      concavity_mean = st.text_input('Concavity Mean')
      area_mean = st.text_input('Area Mean')

    bc_diagnosis = ''
    if st.button('Breast Cancer Test Result'):
      bc_diagnosis = breast_cancer_prediction([
          area_worst,
          concave_points_worst,
          concave_points_mean,
          radius_worst,
          perimeter_worst,
          perimeter_mean,
          concavity_mean,
          area_mean,
      ])

    st.success(bc_diagnosis)

  elif selected == 'Chronic Kidney Disease Prediction':
    st.subheader('Welcome to Chronic Kidney Disease (CKD) Diagnosis')
    st.markdown(
        'Enter key renal function lab results, clinical markers, and symptoms:'
    )

    col1, col2, col3 = st.columns(3)
    with col1:
      SerumCreatinine = st.text_input('Serum Creatinine')
      GFR = st.text_input('Glomerular Filtration Rate (GFR)')
      ProteinInUrine = st.text_input('Protein In Urine')
      Itching = st.text_input('Itching')
    with col2:
      BUNLevels = st.text_input('BUN Levels')
      MuscleCramps = st.text_input('Muscle Cramps')
      FastingBloodSugar = st.text_input('Fasting Blood Sugar')
      SerumElectrolytesSodium = st.text_input('Serum Sodium Electrolytes')
    with col3:
      SystolicBP = st.text_input('Systolic Blood Pressure')
      Age = st.text_input('Age')
      BMI = st.text_input('BMI')

    ckd_diagnosis = ''
    if st.button('CKD Test Result'):
      ckd_diagnosis = ckd_prediction([
          SerumCreatinine,
          GFR,
          ProteinInUrine,
          Itching,
          BUNLevels,
          MuscleCramps,
          FastingBloodSugar,
          SerumElectrolytesSodium,
          SystolicBP,
          Age,
          BMI,
      ])

    st.success(ckd_diagnosis)

  elif selected == 'Liver Disease Prediction':
    st.subheader('Welcome to Liver Disease Diagnosis')

    col1, col2 = st.columns(2)
    with col1:
      age = st.text_input('Age')
      gender_text = st.selectbox('Gender', ['--Select--', 'Female', 'Male'])
      gender = 1 if gender_text == 'Male' else 0
      tot_bilirubin = st.text_input('Total Bilirubin')
      direct_bilirubin = st.text_input('Direct Bilirubin')
      tot_proteins = st.text_input('Total Proteins')
    with col2:
      albumin = st.text_input('Albumin')
      ag_ratio = st.text_input('Albumin and Globulin Ratio')
      sgpt = st.text_input('SGPT (Alamine Aminotransferase)')
      sgot = st.text_input('SGOT (Aspartate Aminotransferase)')
      alkphos = st.text_input('Alkaline Phosphatase (Alkphos)')

    liver_diagnosis = ''
    if st.button('Liver Disease Test Result'):
      liver_diagnosis = liver_disease_prediction([
          age,
          gender,
          tot_bilirubin,
          direct_bilirubin,
          tot_proteins,
          albumin,
          ag_ratio,
          sgpt,
          sgot,
          alkphos,
      ])

    st.success(liver_diagnosis)

  else:
    st.info(
        'Please select a disease prediction model from the dropdown above to'
        ' continue.'
    )


if __name__ == '__main__':
  main()
