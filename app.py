import pandas as pd
import numpy as np
import joblib
import sklearn
from sklearn.linear_model import LogisticRegression
import streamlit as st

st.set_page_config(
    page_title='Breast Cancer Diagnostic Predictor',
    layout='wide',
)

st.title('Breast Cancer Diagnostic Predictor')
st.write(
    'welcome to L-diagnostic. this is our breast cancer prediction model'
)
st.warnning('THIS IS STRICTLY FOR DEMONSTRATION')
# 1. Load your saved model and scaler
model = joblib.load('model.joblib')
scaler = joblib.load('scaler.joblib')

# reference = pd.read_csv("CSV files /breast cancer.csv")

def breast_cancer_prediction(input_data):

    inputs = np.asarray(input_data, dtype = float)
    datas = inputs.reshape(1,-1)
    data = scaler.transform(datas)
    predict = model.predict(data)
    
    if (predict[0] ==0):
        
        st.success("The cancer results shows **Malignant**")
    else:
        st.error("The cancer results shows **Benign**")

def main():
    st.header('Medical Report')
    st.write('Please enter the breast cancer lab report here')

    mean_radius = st.text_input(label='Mean Radius')
    mean_texture = st.text_input(label='Mean Texture')
    mean_perimeter = st.text_input(label='Mean Perimeter')
    mean_area = st.text_input(label='Mean Area')
    mean_smoothness = st.text_input(label='Mean Smoothness')
    mean_compactness = st.text_input(label='Mean Compactness')
    mean_concavity = st.text_input(label='Mean Concavity')
    mean_concave_points = st.text_input(label='Mean Concave Points')
    mean_symmetry = st.text_input(label='Mean Symmetry')
    mean_fractal_dimension = st.text_input(label='Mean Fractal Dimension')

    radius_error = st.text_input(label='Radius Error')
    texture_error = st.text_input(label='Texture Error')
    perimeter_error = st.text_input(label='Perimeter Error')
    area_error = st.text_input(label='Area Error')
    smoothness_error = st.text_input(label='Smoothness Error')
    compactness_error = st.text_input(label='Compactness Error')
    concavity_error = st.text_input(label='Concavity Error')
    concave_points_error = st.text_input(label='Concave Points Error')
    symmetry_error = st.text_input(label='Symmetry Error')
    fractal_dimension_error = st.text_input(label='Fractal Dimension Error')

    worst_radius = st.text_input(label='Worst Radius')
    worst_texture = st.text_input(label='Worst Texture')
    worst_perimeter = st.text_input(label='Worst Perimeter')
    worst_area = st.text_input(label='Worst Area')
    worst_smoothness = st.text_input(label='Worst Smoothness')
    worst_compactness = st.text_input(label='Worst Compactness')
    worst_concavity = st.text_input(label='Worst Concavity')
    worst_concave_points = st.text_input(label='Worst Concave Points')
    worst_symmetry = st.text_input(label='Worst Symmetry')
    worst_fractal_dimension = st.text_input(label='Worst Fractal Dimension')

    #making predictions
    # results= ''
    if st.button("predict"):
        results = breast_cancer_prediction([mean_radius,mean_texture,mean_perimeter,mean_area,mean_smoothness,mean_compactness,mean_concavity,mean_concave_points,mean_symmetry,mean_fractal_dimension,radius_error,texture_error,perimeter_error,area_error,smoothness_error,compactness_error,concavity_error,concave_points_error,symmetry_error,fractal_dimension_error,worst_radius,worst_texture,worst_perimeter,worst_area,worst_smoothness,worst_compactness,worst_concavity,worst_concave_points,worst_symmetry,worst_fractal_dimension])
    
    # st.success(results)





if __name__ == '__main__':
    main()


