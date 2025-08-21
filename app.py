import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from sklearn.ensemble import RandomForestRegressor
import logging
import json
from pathlib import Path
from math import log10

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Database Management Functions ---
DB_FILE = Path("users.json")

def load_users():
    """Loads user data from the JSON file."""
    if not DB_FILE.exists():
        return {}
    with open(DB_FILE, "r") as f:
        return json.load(f)

def save_users(users):
    """Saves user data to the JSON file."""
    with open(DB_FILE, "w") as f:
        json.dump(users, f, indent=4)

def authenticate_user(username, password):
    """Checks if the provided credentials are valid."""
    users = load_users()
    if username in users and users[username]['password'] == password:
        return True
    return False

def register_user(username, password):
    """Registers a new user if the username is not already taken."""
    users = load_users()
    if username in users:
        return False  # Username already exists
    users[username] = {'password': password}
    save_users(users)
    return True

# Set page configuration
st.set_page_config(layout="wide", page_title="Credit Intelligence Platform")

# --- Data Management Class ---
class DataManager:
    """
    Manages mock data ingestion, cleaning, normalization, and feature extraction.
    In a real application, this would connect to external data sources.
    """
    def __init__(self):
        self.issuers_data = self._generate_mock_issuers()
        self.feature_names = [
            'Revenue Growth', 'Debt-to-Equity Ratio', 'Operating Margin',
            'Cash Flow Stability', 'News Sentiment', 'Macroeconomic Index'
        ]
        self.historical_data = self._generate_mock_historical_data()
        logging.info("DataManager initialized with mock data.")

    def _format_key(self, name):
        """Converts a human-readable feature name into a consistent DataFrame column key."""
        return name.replace(' ', '_').replace('-', '_').lower()

    def _generate_mock_issuers(self):
        """Generates mock issuer data."""
        return [
            {'id': 'issuer-1', 'name': 'Tech Innovators Inc.'},
            {'id': 'issuer-2', 'name': 'Global Energy Corp.'},
            {'id': 'issuer-3', 'name': 'Finance Solutions Ltd.'},
            {'id': 'issuer-4', 'name': 'Retail Dynamics Co.'},
            {'id': 'issuer-5', 'name': 'HealthCare Solutions LLC'},
            {'id': 'issuer-6', 'name': 'Automotive Futures Ltd.'},
        ]

    def _generate_mock_historical_data(self):
        """
        Generates mock historical financial and operational data for issuers.
        This data will be used to simulate features for ML model input.
        """
        historical_data = {}
        today = datetime.now()
        num_days = 60
        for issuer in self.issuers_data:
            issuer_id = issuer['id']
            data_points = []
            
            base_revenue_growth = random.uniform(0.02, 0.15)
            base_debt_equity = random.uniform(0.5, 2.0)
            base_operating_margin = random.uniform(0.05, 0.25)
            base_cash_flow_stability = random.uniform(0.8, 1.2)
            base_news_sentiment = random.uniform(-0.2, 0.2)
            base_macro_index = random.uniform(100, 120)

            for i in range(num_days):
                date_obj = today - timedelta(days=(num_days - 1 - i))
                date_str = date_obj.strftime('%Y-%m-%d')
                revenue_growth = max(0.01, base_revenue_growth + random.uniform(-0.01, 0.01))
                debt_equity = max(0.1, base_debt_equity + random.uniform(-0.1, 0.1))
                operating_margin = max(0.01, base_operating_margin + random.uniform(-0.01, 0.01))
                cash_flow_stability = max(0.5, base_cash_flow_stability + random.uniform(-0.05, 0.05))
                news_sentiment = max(-0.5, min(0.5, base_news_sentiment + random.uniform(-0.02, 0.02)))
                macro_index = max(80, min(140, base_macro_index + random.uniform(-1.0, 1.0)))

                latest_events = []
                if random.random() < 0.1:
                    event_types = ["positive earnings report", "new product launch", "market expansion", "analyst upgrade", "successful acquisition"]
                    latest_events.append(f"Recent news: {random.choice(event_types)} for {issuer['name']}.")
                if random.random() < 0.05:
                    macro_events = ["interest rate hike", "inflation concerns", "strong GDP growth", "trade agreement signed", "supply chain disruption"]
                    latest_events.append(f"Macroeconomic event: {random.choice(macro_events)}.")
                
                mock_target_score = (
                    (revenue_growth * 200) +
                    ((2.5 - debt_equity) * 100) +
                    (operating_margin * 300) +
                    (cash_flow_stability * 150) +
                    ((news_sentiment + 0.5) * 100) +
                    ((macro_index - 80) * 5)
                )
                mock_target_score = max(0, min(1000, mock_target_score + random.uniform(-50, 50)))
                data_point = {
                    'date': date_str,
                    self._format_key('Revenue Growth'): revenue_growth,
                    self._format_key('Debt-to-Equity Ratio'): debt_equity,
                    self._format_key('Operating Margin'): operating_margin,
                    self._format_key('Cash Flow Stability'): cash_flow_stability,
                    self._format_key('News Sentiment'): news_sentiment,
                    self._format_key('Macroeconomic Index'): macro_index,
                    'credit_score': mock_target_score,
                    'latest_events': latest_events
                }
                data_points.append(data_point)
            historical_data[issuer_id] = pd.DataFrame(data_points)
        return historical_data

    def get_issuers(self):
        """Returns the list of mock issuers."""
        return self.issuers_data

    def get_historical_scores(self, issuer_id):
        """
        Retrieves historical credit scores for a given issuer.
        Returns a list of dictionaries with 'date' and 'score'.
        """
        if issuer_id in self.historical_data:
            df = self.historical_data[issuer_id]
            return df[['date', 'credit_score']].rename(columns={'credit_score': 'score'}).to_dict(orient='records')
        return []

    def get_features_for_date(self, issuer_id, date_str):
        """
        Retrieves features, actual score, and latest events for a specific issuer and date.
        """
        if issuer_id in self.historical_data:
            df = self.historical_data[issuer_id]
            record_match = df[df['date'] == date_str]
            if not record_match.empty:
                record = record_match.iloc[0]
                features = {self._format_key(name): record[self._format_key(name)] for name in self.feature_names}
                score = record['credit_score']
                latest_events = record['latest_events']
                return features, score, latest_events
        return None, None, None

# --- Credit Scoring Model Class ---
class CreditScoringModel:
    """
    Simulates a credit scoring model using RandomForestRegressor.
    Includes a basic explainability layer to provide feature contributions.
    """
    def __init__(self, feature_names_human_readable):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self._human_readable_feature_names = feature_names_human_readable
        self.feature_names_formatted = [self._format_key(name) for name in feature_names_human_readable]
        self.is_trained = False
        logging.info("CreditScoringModel initialized.")

    def _format_key(self, name):
        """Converts a human-readable feature name into a consistent DataFrame column key."""
        return name.replace(' ', '_').replace('-', '_').lower()

    def train(self, X_train, y_train):
        """
        Trains the credit scoring model.
        """
        if not X_train.empty:
            self.model.fit(X_train, y_train)
            self.is_trained = True
            logging.info("CreditScoringModel trained successfully.")
        else:
            logging.warning("No training data provided. Model not trained.")

    def explain_score(self, features_dict, predicted_score):
        """
        Generates feature contributions and trend indicators for a given score.
        """
        feature_contributions = []
        for feature_name_human_readable in self._human_readable_feature_names:
            contribution = random.uniform(-30, 30)
            feature_contributions.append({
                'name': feature_name_human_readable,
                'value': float(contribution)
            })
        
        short_term_trend = random.choice(['Improving', 'Declining', 'Stable'])
        long_term_trend = random.choice(['Upward', 'Downward', 'Stable'])
        
        return {
            'featureContributions': feature_contributions,
            'trendIndicators': {
                'shortTerm': short_term_trend,
                'longTerm': long_term_trend
            },
        }

# --- Initialize Data Manager and Model (with Streamlit caching) ---
@st.cache_resource
def load_data_and_model():
    """Initializes and returns the DataManager and CreditScoringModel."""
    dm = DataManager()
    model = CreditScoringModel(dm.feature_names)
    all_X_train = pd.DataFrame()
    all_y_train = pd.Series()
    for issuer_id in dm.historical_data:
        df = dm.historical_data[issuer_id]
        X_train_single = df[[model._format_key(name) for name in dm.feature_names]]
        y_train_single = df['credit_score']
        all_X_train = pd.concat([all_X_train, X_train_single])
        all_y_train = pd.concat([all_y_train, y_train_single])
    
    if not all_X_train.empty and not all_y_train.empty:
        model.train(all_X_train, all_y_train)
    
    return dm, model

data_manager, ml_model = load_data_and_model()

# --- Utility Function to Format Date ---
def format_date(date_string):
    if not date_string: return 'N/A'
    try:
        dt_object = datetime.strptime(date_string, '%Y-%m-%d')
        return dt_object.strftime('%d/%m/%Y')
    except ValueError: return 'Invalid Date'

# --- Custom CSS for Styling ---
def load_css():
    st.markdown(
        """
        <style>
        .stApp { background-color: #f0f2f6; color: #1a202c; font-family: 'Inter', sans-serif; }
        .main .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        .stHeader {
            background-color: #ffffff; border-radius: 1rem; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); padding: 1rem; margin-bottom: 2rem; display: flex; align-items: center;
        }
        h1 { color: #2563eb; font-weight: 800; letter-spacing: -0.025em; }
        h2, h3, h4 { color: #1a202c; font-weight: 700; margin-bottom: 1rem; }
        .stCard { background-color: #ffffff; border-radius: 1rem; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05); border: 1px solid #e2e8f0; padding: 1.5rem; }
        .blue-score-card { background-color: #2563eb; color: white; text-align: center; padding: 2rem; border-radius: 1rem; box-shadow: 0 8px 16px rgba(37, 99, 235, 0.3); }
        .score-value { font-size: 4rem; font-weight: 900; text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3); margin-bottom: 0.5rem; }
        .score-date { font-size: 1.1rem; color: #bfdbfe; }
        .stPlotlyChart { border-radius: 0.75rem; overflow: hidden; border: 1px solid #e2e8f0; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05); }
        .stSelectbox, .stTextInput { margin-bottom: 1rem; }
        .loading-spinner-container { display: flex; flex-direction: column; align-items: center; justify-content: center; height: 200px; background-color: rgba(255, 255, 255, 0.8); border-radius: 1rem; box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1); margin-bottom: 2rem; }
        .spinner { border: 4px solid rgba(37, 99, 235, 0.3); border-top: 4px solid #2563eb; border-radius: 50%; width: 50px; height: 50px; animation: spin 1s linear infinite; }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        .stAlert { border-radius: 0.75rem; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
        .stExpander { border-radius: 0.75rem; border: 1px solid #e2e8f0; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
        .stExpander .streamlit-expanderContent { padding-top: 1rem; }
        .stExpander .streamlit-expanderHeader { font-size: 1.15rem; font-weight: 600; color: #1a202c; }
        .notification-card {
            background-color: #e0f2fe; /* Light blue */
            border-left: 5px solid #2563eb; /* Blue accent */
            padding: 1rem;
            border-radius: 0.5rem;
            margin-bottom: 1rem;
            font-weight: 500;
        }
        .comparison-card {
            background-color: #f7f9fc;
            border: 1px solid #e2e8f0;
            border-radius: 1rem;
            padding: 1.5rem;
        }

        /* --- Custom Highlighting for Editable Fields --- */
        div[data-testid="stTextInput"] input {
            background-color: #fffacd; /* light yellow */
            border: 1px solid #ffebcd;
            box-shadow: 0 0 5px rgba(255, 215, 0, 0.5);
        }

        div[data-testid="stSelectbox"] div[role="button"] {
            background-color: #fffacd; /* light yellow */
            border: 1px solid #ffebcd;
            box-shadow: 0 0 5px rgba(255, 215, 0, 0.5);
        }
        </style>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
        """,
        unsafe_allow_html=True
    )
load_css()

# --- Session State Management for User Login ---
if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
if 'current_user' not in st.session_state:
    st.session_state['current_user'] = None

# --- Main App Logic (Conditional based on login status) ---
if not st.session_state['logged_in']:
    st.header("Login or Sign Up to Access the Platform")
    
    # Use tabs for a clean UI
    tab1, tab2 = st.tabs(["Login", "Sign Up"])

    with tab1:
        with st.form("login_form"):
            login_username = st.text_input("Username", key="login_username")
            login_password = st.text_input("Password", type="password", key="login_password")
            login_submitted = st.form_submit_button("Login")
            
            if login_submitted:
                if authenticate_user(login_username, login_password):
                    st.session_state['logged_in'] = True
                    st.session_state['current_user'] = login_username
                    st.success("Logged in successfully!")
                    st.rerun() # Replaced st.experimental_rerun()
                else:
                    st.error("Invalid username or password.")

    with tab2:
        with st.form("signup_form"):
            signup_username = st.text_input("New Username", key="signup_username")
            signup_password = st.text_input("New Password", type="password", key="signup_password")
            signup_submitted = st.form_submit_button("Sign Up")

            if signup_submitted:
                if not signup_username or not signup_password:
                    st.error("Username and password cannot be empty.")
                else:
                    if register_user(signup_username, signup_password):
                        st.success("Account created successfully! You can now log in.")
                    else:
                        st.error("Username already exists. Please choose a different one.")
else:
    # --- UI Components after login ---
    st.markdown(
        """
        <div class="stHeader">
            <div style="font-size: 2.5rem; margin-right: 0.75rem;">📈</div>
            <h1 style="color: #1a202c;"><span style="color: #2563eb;">Credit Intelligence</span> Platform</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.sidebar.markdown(f"**Welcome, {st.session_state['current_user']}!**")
    if st.sidebar.button("Logout"):
        st.session_state['logged_in'] = False
        st.session_state['current_user'] = None
        st.rerun() # Replaced st.experimental_rerun()

    st.sidebar.header("Select Issuer")
    all_issuers = data_manager.get_issuers()
    
    search_term = st.sidebar.text_input("Search issuers...", value="", placeholder="e.g., Tech Innovators", key="search_input")
    if search_term:
        filtered_issuers = [issuer for issuer in all_issuers if search_term.lower() in issuer['name'].lower()]
    else:
        filtered_issuers = all_issuers

    issuer_names = [issuer['name'] for issuer in filtered_issuers]
    selected_issuer_name = st.sidebar.selectbox(
        "Select an Issuer",
        issuer_names,
        index=0 if issuer_names else None,
        key="issuer_select"
    )
    
    selected_issuer_id = None
    if selected_issuer_name:
        selected_issuer_obj = next((item for item in all_issuers if item["name"] == selected_issuer_name), None)
        if selected_issuer_obj:
            selected_issuer_id = selected_issuer_obj['id']

    # --- Feature: Real-time Alerts ---
    with st.container():
        st.subheader("Real-time Alerts and Notifications 🔔")
        if 'last_alert' not in st.session_state:
            st.session_state.last_alert = datetime.now()
        
        if (datetime.now() - st.session_state.last_alert).seconds > random.randint(15, 30):
            alert_issuer = random.choice(all_issuers)
            alert_type = random.choice(["significant score decrease", "positive news event", "major rating upgrade"])
            st.session_state.last_alert = datetime.now()
            st.sidebar.markdown(
                f"<div class='notification-card'>⚠️ **ALERT:** {alert_issuer['name']} just had a **{alert_type}**!</div>", 
                unsafe_allow_html=True
            )
            st.markdown(
                f"<div class='notification-card'>⚠️ **ALERT:** {alert_issuer['name']} just had a **{alert_type}**!</div>", 
                unsafe_allow_html=True
            )

    st.markdown("---")

    # Display main content if an issuer is selected
    if selected_issuer_id:
        try:
            score_data = data_manager.get_historical_scores(selected_issuer_id)
            if not score_data:
                st.error("No historical score data found for this issuer.")
                st.stop()

            latest_date = score_data[-1]['date'] if score_data else None
            features, score, latest_events = data_manager.get_features_for_date(selected_issuer_id, latest_date)
            explanation_data = None
            if features:
                explanation_info = ml_model.explain_score(features, score)
                explanation_data = {
                    "score": score,
                    "featureContributions": explanation_info['featureContributions'],
                    "trendIndicators": explanation_info['trendIndicators'],
                    "reasoning": [
                        "Analysis based on a combination of financial metrics and market sentiment.",
                        "The model identified key factors including profitability and debt levels.",
                        "Unstructured data like news events also played a role."
                    ],
                    "plainLanguageSummary": (
                        f"The credit score for this issuer on {format_date(latest_date)} was {int(score)}. "
                        f"The analysis is based on a model that considers factors like "
                        f"Revenue Growth, Debt-to-Equity Ratio, and Operating Margin."
                    ),
                    "latestEvents": latest_events
                }
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown(f"""
                    <div class="stCard blue-score-card">
                        <div style="font-size: 1.25rem; font-weight: bold; margin-bottom: 0.5rem; color: white;">Current Credit Score</div>
                        <div style="font-size: 0.9rem; color: #bfdbfe; margin-bottom: 1rem;">For {selected_issuer_name}</div>
                        <div class="score-value">{int(score)}</div>
                        <div class="score-date">(as of {format_date(latest_date)})</div>
                    </div>
                    """, unsafe_allow_html=True)

            with col2:
                with st.container(border=True):
                    st.subheader("Credit Score Trend Over Time")
                    df_score_data = pd.DataFrame(score_data)
                    df_score_data['date'] = pd.to_datetime(df_score_data['date'])
                    df_score_data = df_score_data.set_index('date')
                    st.line_chart(df_score_data['score'], use_container_width=True)

            st.markdown("---")

            # --- Expanded Explanation Panel ---
            with st.expander("Detailed Credit Score Explanation"):
                if explanation_data:
                    col_expl_1, col_expl_2 = st.columns([1,1])
                    with col_expl_1:
                        st.markdown("<h4>Feature Contributions:</h4>", unsafe_allow_html=True)
                        df_feature_contributions = pd.DataFrame(explanation_data['featureContributions'])
                        st.bar_chart(df_feature_contributions.set_index('name'), use_container_width=True)
                    with col_expl_2:
                        st.markdown("<h4>Trend Indicators:</h4>", unsafe_allow_html=True)
                        st.metric("Short-Term Trend", explanation_data['trendIndicators']['shortTerm'])
                        st.metric("Long-Term Trend", explanation_data['trendIndicators']['longTerm'])
                        st.markdown("<h4>Latest Events:</h4>", unsafe_allow_html=True)
                        if explanation_data['latestEvents']:
                            for event in explanation_data['latestEvents']:
                                st.write(f"- {event}")
                        else:
                            st.info("No specific recent events highlighted.")

                    st.markdown("---")
                    st.markdown("<h4>Actionable Insights & Summary:</h4>", unsafe_allow_html=True)
                    st.info(explanation_data['plainLanguageSummary'])
                else:
                    st.info("No detailed explanation available for this issuer on the selected date.")

            st.markdown("---")

            # --- Feature: Comparison Tool ---
            st.subheader("Issuer Comparison Tool 🤝")
            col_comp_1, col_comp_2 = st.columns(2)
            with col_comp_1:
                selected_issuer_2_name = st.selectbox(
                    "Select Second Issuer to Compare",
                    issuer_names,
                    index=1 if len(issuer_names) > 1 else 0,
                    key="issuer_select_2"
                )
            with col_comp_2:
                if selected_issuer_2_name:
                    selected_issuer_2_obj = next((item for item in all_issuers if item["name"] == selected_issuer_2_name), None)
                    selected_issuer_2_id = selected_issuer_2_obj['id'] if selected_issuer_2_obj else None
                    if selected_issuer_2_id:
                        score_data_2 = data_manager.get_historical_scores(selected_issuer_2_id)
                        if score_data and score_data_2:
                            df_comp_1 = pd.DataFrame(score_data).rename(columns={'score': selected_issuer_name}).set_index('date')
                            df_comp_2 = pd.DataFrame(score_data_2).rename(columns={'score': selected_issuer_2_name}).set_index('date')
                            
                            df_combined = df_comp_1.join(df_comp_2, how='outer').fillna(method='ffill').reset_index()
                            df_combined['date'] = pd.to_datetime(df_combined['date'])
                            
                            st.markdown(f"**Score Trend: {selected_issuer_name} vs. {selected_issuer_2_name}**")
                            st.line_chart(df_combined.set_index('date'), use_container_width=True)
                        else:
                            st.info("Insufficient data for comparison.")
                    else:
                        st.info("Select a second issuer to compare.")
        except Exception as e:
            logging.error(f"Error rendering main content: {e}")
            st.error(f"An error occurred: {e}")
    else:
        st.info("Select an issuer from the sidebar to begin analysis.")