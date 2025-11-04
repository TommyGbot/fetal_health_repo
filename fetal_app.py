

# Import libraries
import streamlit as st
import pandas as pd
import pickle
import warnings
import numpy as np
warnings.filterwarnings('ignore')

import random
st.markdown(
    """
    <div style='
        background-color:#f0f0f0;
        border-radius:10px;
        padding:10px 15px;
        margin-bottom:20px;
        font-size:13px;
        color:#444;
    '>
    <b>Disclaimer:</b><br>
    Tool used: ChatGPT (GPT-4 or newer)<br>
    Purpose: Guidance on including weights in a Voting Classifier fit, calculating weighted feature importances,
    debugging <code>predict_proba()</code>, applying color styling to prediction columns, and labeling numeric
    predictions as <i>'Normal'</i>, <i>'Suspect'</i>, or <i>'Pathological'</i>. General debugging. How to write in html
    </div>
    """,
    unsafe_allow_html=True
)
st.title('Fetal Health Classification: A Machine Learning App') 

st.image('fetal_health_image.gif', width=600)
st.markdown(
    "<p style='color: grey; font-size: 12px;'>Utilize our advanced Machine Learning application "
    "to predict fetal health classifications</p>",
    unsafe_allow_html=True
)



decision_tree = open('dt_fetal.pickle', 'rb') 
clf1 = pickle.load(decision_tree) 
random_forest = open('rf_fetal.pickle', 'rb') 
clf2 = pickle.load(random_forest)
adaboost = open('ADA_fetal.pickle', 'rb') 
clf3 = pickle.load(adaboost)
voting = open('Voting_fetal.pickle', 'rb') 
clf = pickle.load(voting)

decision_tree.close()
random_forest.close()
adaboost.close()
voting.close()



#---------------------------------------------------------------------------------------------
# Using Default (Original) Dataset to Automate Few Items
#---------------------------------------------------------------------------------------------
# Load the default dataset
default_df = pd.read_csv('fetal_health.csv')
default_df = default_df.dropna().reset_index(drop = True) 
# NOTE: drop = True is used to avoid adding a new column for old index
nopred =  default_df.drop(columns = ['fetal_health'])

# Create a sidebar for input collection
st.sidebar.header('Fetal Health Features Input')
fetal_file = st.sidebar.file_uploader("Upload a fetal health CSV", type=["csv"])
st.sidebar.warning("Ensure your data strictly follows the format outlined blow")
st.sidebar.dataframe(nopred.head(5), use_container_width=True)


model = st.sidebar.radio("Choose model for Prediction)", ['Random Forest','Decision Tree','AdaBoost','Soft Voting'], horizontal=False)
st.sidebar.info('You selected: '+ model)

if fetal_file:
    st.success("""
    CSV uploaded Successfully
    """)
else:
    st.info("""
    Please choose a data input method to proceed
    """)




if model == 'Random Forest':
   user_df = pd.read_csv(fetal_file) # User provided data
   original_df = nopred # Original data to create ML model
   
   # Ensure the order of columns in user data is in the same order as that of original data
   user_df = user_df[original_df.columns]

   # Concatenate two dataframes together along rows (axis = 0)
   combined_df = pd.concat([original_df, user_df], axis = 0)

   # Number of rows in original dataframe
   original_rows = original_df.shape[0]

   # Create dummies for the combined dataframe
   combined_df_encoded = pd.get_dummies(combined_df)

   # Split data into original and user dataframes using row index
   original_df_encoded = combined_df_encoded[:original_rows]
   user_df_encoded = combined_df_encoded[original_rows:]

   # Predictions for user data
   user_pred = clf2.predict(user_df_encoded)
   user_prob = clf2.predict_proba(user_df_encoded)
 
   class_indices = {int(cls): i for i, cls in enumerate(clf2.classes_)}
   pred_prob = []
   for i in range(len(user_pred)):
    pred_class = int(user_pred[i])
    prob_index = class_indices[pred_class]
    pred_prob.append(user_prob[i, prob_index])

   user_df['Predicted Fetal Health'] = user_pred
   user_df['Prediction Probability (%)'] = np.round(np.array(pred_prob) * 100, 2)

   # Map numeric outcomes to readable categories
   outcome_map = {1: 'Normal', 2: 'Suspect', 3: 'Pathological'}
   user_df['Predicted Fetal Health'] = user_df['Predicted Fetal Health'].map(outcome_map)
   # Define a color map for each class
   def color_fetal_health(val):
    color_map = {
        'Normal': 'background-color: #b6fcb6',      # light green
        'Suspect': 'background-color: #fff8b6',     # light yellow
        'Pathological': 'background-color: #ffb6b6' # light red
    }
    return color_map.get(val, '')

  # Apply stylings
   styled_df = user_df.style.applymap(color_fetal_health, subset=['Predicted Fetal Health'])

   st.subheader("Predicting Your Fetal Health Outcome")
   st.dataframe(styled_df)



   # Showing additional items in tabs
   st.subheader("Model Performance and Insights")
   tab1, tab2, tab3 = st.tabs(["Confusion Matrix", "Classification Report", "Feature Importance"])
   # Tab 1: confusion matrix
   with tab1:
        st.write("### Confusion Matrix")
        st.image('rf_confusion_mat.svg')
        #st.caption("Features used in this prediction are ranked by relative importance.")
   # Tab 2: classification report
   with tab2:
        st.write("### Classification Report")
        report_df = pd.read_csv('rf_class_report.csv')
        st.dataframe(report_df)
        st.caption("Classification Report: Precision, Recall, F1-Score, and Support for each health condition")

   # Tab 3: feature importance
   with tab3:
        st.write("### Feature Importance")
        st.image('rf_feature_imp.svg')
        st.caption("Features used in this prediction are ranked by relative importance.")

if model == 'Decision Tree':
   user_df = pd.read_csv(fetal_file) # User provided data
   original_df = nopred # Original data to create ML model
   
   # Ensure the order of columns in user data is in the same order as that of original data
   user_df = user_df[original_df.columns]

   # Concatenate two dataframes together along rows (axis = 0)
   combined_df = pd.concat([original_df, user_df], axis = 0)

   # Number of rows in original dataframe
   original_rows = original_df.shape[0]

   # Create dummies for the combined dataframe
   combined_df_encoded = pd.get_dummies(combined_df)

   # Split data into original and user dataframes using row index
   original_df_encoded = combined_df_encoded[:original_rows]
   user_df_encoded = combined_df_encoded[original_rows:]

   # Predictions for user data
   user_pred = clf1.predict(user_df_encoded)
   user_prob = clf1.predict_proba(user_df_encoded)
 
   class_indices = {int(cls): i for i, cls in enumerate(clf1.classes_)}
   pred_prob = []
   for i in range(len(user_pred)):
    pred_class = int(user_pred[i])
    prob_index = class_indices[pred_class]
    pred_prob.append(user_prob[i, prob_index])

   user_df['Predicted Fetal Health'] = user_pred
   user_df['Prediction Probability (%)'] = np.round(np.array(pred_prob) * 100, 2)

   # Map numeric outcomes to readable categories
   outcome_map = {1: 'Normal', 2: 'Suspect', 3: 'Pathological'}
   user_df['Predicted Fetal Health'] = user_df['Predicted Fetal Health'].map(outcome_map)
   # Define a color map for each class
   def color_fetal_health(val):
    color_map = {
        'Normal': 'background-color: #b6fcb6',      # light green
        'Suspect': 'background-color: #fff8b6',     # light yellow
        'Pathological': 'background-color: #ffb6b6' # light red
    }
    return color_map.get(val, '')

  # Apply stylings
   styled_df = user_df.style.applymap(color_fetal_health, subset=['Predicted Fetal Health'])

   st.subheader("Predicting Your Fetal Health Outcome")
   st.dataframe(styled_df)



   # Showing additional items in tabs
   st.subheader("Model Performance and Insights")
   tab1, tab2, tab3 = st.tabs(["Confusion Matrix", "Classification Report", "Feature Importance"])
   # Tab 1: confusion matrix
   with tab1:
        st.write("### Confusion Matrix")
        st.image('dt_confusion_mat.svg')
        #st.caption("Features used in this prediction are ranked by relative importance.")
   # Tab 2: classification report
   with tab2:
        st.write("### Classification Report")
        report_df = pd.read_csv('dt_class_report.csv')
        st.dataframe(report_df)
        st.caption("Classification Report: Precision, Recall, F1-Score, and Support for each health condition")

   # Tab 3: feature importance
   with tab3:
        st.write("### Feature Importance")
        st.image('dt_feature_imp.svg')
        st.caption("Features used in this prediction are ranked by relative importance.")

if model == 'AdaBoost':
   user_df = pd.read_csv(fetal_file) # User provided data
   original_df = nopred # Original data to create ML model
   
   # Ensure the order of columns in user data is in the same order as that of original data
   user_df = user_df[original_df.columns]

   # Concatenate two dataframes together along rows (axis = 0)
   combined_df = pd.concat([original_df, user_df], axis = 0)

   # Number of rows in original dataframe
   original_rows = original_df.shape[0]

   # Create dummies for the combined dataframe
   combined_df_encoded = pd.get_dummies(combined_df)

   # Split data into original and user dataframes using row index
   original_df_encoded = combined_df_encoded[:original_rows]
   user_df_encoded = combined_df_encoded[original_rows:]

   # Predictions for user data
   user_pred = clf3.predict(user_df_encoded)
   user_prob = clf3.predict_proba(user_df_encoded)
 
   class_indices = {int(cls): i for i, cls in enumerate(clf3.classes_)}
   pred_prob = []
   for i in range(len(user_pred)):
    pred_class = int(user_pred[i])
    prob_index = class_indices[pred_class]
    pred_prob.append(user_prob[i, prob_index])

   user_df['Predicted Fetal Health'] = user_pred
   user_df['Prediction Probability (%)'] = np.round(np.array(pred_prob) * 100, 2)

   # Map numeric outcomes to readable categories
   outcome_map = {1: 'Normal', 2: 'Suspect', 3: 'Pathological'}
   user_df['Predicted Fetal Health'] = user_df['Predicted Fetal Health'].map(outcome_map)
   # Define a color map for each class
   def color_fetal_health(val):
    color_map = {
        'Normal': 'background-color: #b6fcb6',      # light green
        'Suspect': 'background-color: #fff8b6',     # light yellow
        'Pathological': 'background-color: #ffb6b6' # light red
    }
    return color_map.get(val, '')

  # Apply stylings
   styled_df = user_df.style.applymap(color_fetal_health, subset=['Predicted Fetal Health'])

   st.subheader("Predicting Your Fetal Health Outcome")
   st.dataframe(styled_df)



   # Showing additional items in tabs
   st.subheader("Model Performance and Insights")
   tab1, tab2, tab3 = st.tabs(["Confusion Matrix", "Classification Report", "Feature Importance"])
   # Tab 1: confusion matrix
   with tab1:
        st.write("### Confusion Matrix")
        st.image('ADA_confusion_mat.svg')
        #st.caption("Features used in this prediction are ranked by relative importance.")
   # Tab 2: classification report
   with tab2:
        st.write("### Classification Report")
        report_df = pd.read_csv('ADA_class_report.csv')
        st.dataframe(report_df)
        st.caption("Classification Report: Precision, Recall, F1-Score, and Support for each health condition")

   # Tab 3: feature importance
   with tab3:
        st.write("### Feature Importance")
        st.image('ADA_feature_imp.svg')
        st.caption("Features used in this prediction are ranked by relative importance.")

if model == 'Soft Voting':
   user_df = pd.read_csv(fetal_file) # User provided data
   original_df = nopred # Original data to create ML model
   
   # Ensure the order of columns in user data is in the same order as that of original data
   user_df = user_df[original_df.columns]

   # Concatenate two dataframes together along rows (axis = 0)
   combined_df = pd.concat([original_df, user_df], axis = 0)

   # Number of rows in original dataframe
   original_rows = original_df.shape[0]

   # Create dummies for the combined dataframe
   combined_df_encoded = pd.get_dummies(combined_df)

   # Split data into original and user dataframes using row index
   original_df_encoded = combined_df_encoded[:original_rows]
   user_df_encoded = combined_df_encoded[original_rows:]

   # Predictions for user data
   user_pred = clf.predict(user_df_encoded)
   user_prob = clf.predict_proba(user_df_encoded)
 
   class_indices = {int(cls): i for i, cls in enumerate(clf.classes_)}
   pred_prob = []
   for i in range(len(user_pred)):
    pred_class = int(user_pred[i])
    prob_index = class_indices[pred_class]
    pred_prob.append(user_prob[i, prob_index])

   user_df['Predicted Fetal Health'] = user_pred
   user_df['Prediction Probability (%)'] = np.round(np.array(pred_prob) * 100, 2)

   # Map numeric outcomes to readable categories
   outcome_map = {1: 'Normal', 2: 'Suspect', 3: 'Pathological'}
   user_df['Predicted Fetal Health'] = user_df['Predicted Fetal Health'].map(outcome_map)
   # Define a color map for each class
   def color_fetal_health(val):
    color_map = {
        'Normal': 'background-color: #b6fcb6',      # light green
        'Suspect': 'background-color: #fff8b6',     # light yellow
        'Pathological': 'background-color: #ffb6b6' # light red
    }
    return color_map.get(val, '')

  # Apply stylings
   styled_df = user_df.style.applymap(color_fetal_health, subset=['Predicted Fetal Health'])

   st.subheader("Predicting Your Fetal Health Outcome")
   st.dataframe(styled_df)



   # Showing additional items in tabs
   st.subheader("Model Performance and Insights")
   tab1, tab2, tab3 = st.tabs(["Confusion Matrix", "Classification Report", "Feature Importance"])
   # Tab 1: confusion matrix
   with tab1:
        st.write("### Confusion Matrix")
        st.image('Voting_confusion_mat.svg')
        #st.caption("Features used in this prediction are ranked by relative importance.")
   # Tab 2: classification report
   with tab2:
        st.write("### Classification Report")
        report_df = pd.read_csv('Voting_class_report.csv')
        st.dataframe(report_df)
        st.caption("Classification Report: Precision, Recall, F1-Score, and Support for each health condition")

   # Tab 3: feature importance
   with tab3:
        st.write("### Feature Importance")
        st.image('voting_feature_imp.svg')
        st.caption("Features used in this prediction are ranked by relative importance.")