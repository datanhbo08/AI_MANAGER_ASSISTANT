from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from groq import Groq
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import io
import base64
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

app = Flask(__name__)
CORS(app)

# ===============================
# CONFIGURATION FROM .ENV
# ===============================
GROQ_API_KEY = os.getenv('GROQ_API_KEY')
FLASK_ENV = os.getenv('FLASK_ENV', 'development')
FLASK_DEBUG = os.getenv('FLASK_DEBUG', 'True').lower() == 'true'

# Validate API key
if not GROQ_API_KEY or GROQ_API_KEY == "your_actual_groq_api_key_here":
    print("WARNING: Please set your GROQ_API_KEY in .env file")
    GROQ_API_KEY = None

class GroqChatbot:
    def __init__(self, api_key):
        self.api_key = api_key
        self.conversation_history = []
        self.working_model = None
        
        if api_key:
            try:
                self.client = Groq(api_key=api_key)
                self._discover_working_model()
            except Exception as e:
                print(f"ERROR: Groq API Failed - {e}")
                self.client = None
        else:
            print("INFO: No API key provided - Running in Local Mode")
            self.client = None
    
    def _discover_working_model(self):
        """Tự động tìm model đang hoạt động"""
        available_models = [
            "llama-3.1-8b-instant",      # Đang hoạt động
            "mixtral-8x7b-32768",        # Backup 1
            "gemma2-9b-it",              # Backup 2
        ]
        
        for model in available_models:
            try:
                print(f"Testing model: {model}")
                response = self.client.chat.completions.create(
                    messages=[{"role": "user", "content": "ping"}],
                    model=model,
                    max_tokens=5
                )
                self.working_model = model
                print(f"SUCCESS: Using model {model}")
                return
            except Exception as e:
                print(f"Model {model} failed: {e}")
        
        print("ERROR: No working models found")
        self.client = None
    
    def chat(self, message):
        if self.client and self.working_model:
            try:
                response = self.client.chat.completions.create(
                    messages=[
                        {
                            "role": "system", 
                            "content": "You are an AI Manager Assistant for data analysis and machine learning. Keep responses professional and helpful."
                        },
                        {
                            "role": "user", 
                            "content": message
                        }
                    ],
                    model=self.working_model,
                    temperature=0.7,
                    max_tokens=400
                )
                
                bot_response = response.choices[0].message.content
                self.conversation_history.append(f"User: {message}")
                self.conversation_history.append(f"Assistant: {bot_response}")
                
                return bot_response
                
            except Exception as e:
                print(f"API call failed: {e}")
                # Thử tìm lại model mới
                self._discover_working_model()
                return self.fallback_chat(message)
        
        return self.fallback_chat(message)
    
    def fallback_chat(self, message):
        message_lower = message.lower()
        
        if any(word in message_lower for word in ['hello', 'hi', 'hey']):
            return "Hello! I'm your AI Manager Assistant. I can help with data analysis and ML tasks."
        elif 'help' in message_lower:
            return """I can help you with:

DATA ANALYSIS
• Load penguins dataset
• Show data statistics  
• Create visualizations

MACHINE LEARNING
• Train classification models
• Predict penguin species

Try: 'load data', 'analyze data', 'train model', 'predict 45 17 210 4200'"""
        else:
            return f"I understand: '{message}'. I specialize in data analysis tasks. Try 'help' for commands."
    
    def fallback_chat(self, message, prefix=""):
        message_lower = message.lower()
        
        if any(word in message_lower for word in ['hello', 'hi', 'hey']):
            return f"{prefix}AI: Hello! I'm your AI Manager Assistant. I can help with data analysis and ML tasks."
        elif 'help' in message_lower:
            return f"""{prefix}AI: I can help you with:

DATA ANALYSIS
• Load penguins dataset
• Statistical analysis
• Data visualization

MACHINE LEARNING
• Train classification models
• Predict penguin species
• Model evaluation

Try: 'load data', 'analyze data', 'train model', 'predict 45 17 210 4200'"""
        elif any(word in message_lower for word in ['data', 'analysis']):
            return f"{prefix}DATA: I can analyze the penguins dataset with comprehensive statistics and visualizations."
        elif any(word in message_lower for word in ['model', 'machine learning']):
            return f"{prefix}ML: I can build and train machine learning models to classify penguin species with high accuracy."
        else:
            return f"{prefix}AI: I understand you're asking about: '{message}'. As your AI assistant, I specialize in data analysis tasks."

# ===============================
# DATA ANALYZER
# ===============================
class DataAnalyzer:
    def __init__(self):
        self.dataset = None
    
    def load_data(self):
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
        self.dataset = pd.read_csv(url)
        return f"SUCCESS: Loaded {len(self.dataset)} penguins with {len(self.dataset.columns)} features"
    
    def show_analysis(self):
        if self.dataset is None: 
            return "ERROR: Please load data first!"
        
        analysis = []
        analysis.append("PENGUINS DATASET ANALYSIS")
        analysis.append(f"• Dataset: {self.dataset.shape[0]} rows, {self.dataset.shape[1]} columns")
        analysis.append(f"• Species: {self.dataset['species'].value_counts().to_dict()}")
        analysis.append(f"• Islands: {self.dataset['island'].value_counts().to_dict()}")
        analysis.append(f"• Missing values: {self.dataset.isnull().sum().sum()}")
        
        return "\n".join(analysis)
    
    def create_charts(self):
        if self.dataset is None: 
            return "ERROR: Please load data first!"
        
        data_clean = self.dataset.dropna()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        data_clean['species'].value_counts().plot(kind='bar', ax=ax1, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        ax1.set_title('Penguin Species Distribution')
        ax1.set_ylabel('Count')
        
        colors = {'Adelie': '#FF6B6B', 'Chinstrap': '#4ECDC4', 'Gentoo': '#45B7D1'}
        for species in data_clean['species'].unique():
            species_data = data_clean[data_clean['species'] == species]
            ax2.scatter(species_data['bill_length_mm'], species_data['bill_depth_mm'], 
                       label=species, color=colors[species], alpha=0.7)
        ax2.set_xlabel('Bill Length (mm)')
        ax2.set_ylabel('Bill Depth (mm)')
        ax2.set_title('Bill Dimensions by Species')
        ax2.legend()
        
        plt.tight_layout()
        
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        chart_url = base64.b64encode(img.getvalue()).decode()
        plt.close()
        
        return f"data:image/png;base64,{chart_url}"

# ===============================
# ML MODEL
# ===============================
class MLModel:
    def __init__(self):
        self.model = None
        self.is_trained = False
    
    def train_model(self, dataset):
        data_clean = dataset.dropna()
        features = data_clean[['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']]
        target = data_clean['species']
        
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(features, target)
        
        accuracy = self.model.score(features, target)
        self.is_trained = True
        return f"SUCCESS: Model trained! Accuracy: {accuracy:.1%}"
    
    def predict(self, bill_length, bill_depth, flipper_length, body_mass):
        if not self.is_trained: 
            return "ERROR: Please train model first!"
        
        features = np.array([[bill_length, bill_depth, flipper_length, body_mass]])
        prediction = self.model.predict(features)[0]
        probability = self.model.predict_proba(features)[0]
        
        result = f"PREDICTION RESULT\n"
        result += f"Predicted species: {prediction}\n\n"
        result += "Confidence Scores:\n"
        for i, species in enumerate(self.model.classes_):
            result += f"• {species}: {probability[i]:.1%}\n"
        
        return result

# ===============================
# MAIN ASSISTANT
# ===============================
class ManagerAssistant:
    def __init__(self, api_key):
        self.chatbot = GroqChatbot(api_key)
        self.analyzer = DataAnalyzer()
        self.ml_model = MLModel()
        self.data_loaded = False
        self.model_trained = False
    
    def process_command(self, command):
        command_lower = command.lower()
        
        if "load data" in command_lower:
            result = self.analyzer.load_data()
            self.data_loaded = True
            return result
        
        elif "analyze" in command_lower and "data" in command_lower:
            if not self.data_loaded: 
                return "ERROR: Please load data first using 'load data'!"
            return self.analyzer.show_analysis()
        
        elif "chart" in command_lower or "visualize" in command_lower:
            if not self.data_loaded: 
                return "ERROR: Please load data first using 'load data'!"
            return self.analyzer.create_charts()
        
        elif "train model" in command_lower:
            if not self.data_loaded: 
                return "ERROR: Please load data first using 'load data'!"
            result = self.ml_model.train_model(self.analyzer.dataset)
            self.model_trained = True
            return result
        
        elif "predict" in command_lower:
            if not self.model_trained: 
                return "ERROR: Please train model first using 'train model'!"
            
            import re
            numbers = re.findall(r'\d+', command)
            if len(numbers) >= 4:
                return self.ml_model.predict(
                    float(numbers[0]), float(numbers[1]), 
                    float(numbers[2]), float(numbers[3])
                )
            else:
                return "USAGE: predict 45 17 210 4200"
        
        elif "help" in command_lower:
            return self.get_help_message()
        
        elif "status" in command_lower:
            return self.get_system_status()
        
        else:
            return self.chatbot.chat(command)
    
    def get_help_message(self):
        api_status = "Connected to Groq API" if self.chatbot.client else "Local Mode"
        return f"""AI MANAGER ASSISTANT - {api_status}

DATA ANALYSIS:
• "load data" - Load penguins dataset
• "analyze data" - Show comprehensive analysis
• "show charts" - Create visualizations

MACHINE LEARNING:
• "train model" - Train classification model
• "predict 45 17 210 4200" - Predict species

SYSTEM:
• "help" - Show this message
• "status" - Check system status

CHAT: Ask any questions!"""
    
    def get_system_status(self):
        api_status = "CONNECTED" if self.chatbot.client else "OFFLINE (Local Mode)"
        
        status = f"""SYSTEM STATUS

Data: {'LOADED' if self.data_loaded else 'NOT LOADED'}
ML Model: {'TRAINED' if self.model_trained else 'NOT TRAINED'}
Groq API: {api_status}"""

        if not self.data_loaded:
            status += "\n\nNext: Start with 'load data'"
        elif not self.model_trained:
            status += "\n\nNext: Then 'train model'"
        else:
            status += "\n\nNext: Ready for predictions!"
        
        return status

# ===============================
# FLASK APP
# ===============================
assistant = ManagerAssistant(GROQ_API_KEY)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        user_input = data.get('userInput', '')
        
        response = assistant.process_command(user_input)
        
        return jsonify({
            'response': response,
            'success': True
        })
        
    except Exception as e:
        return jsonify({
            'response': f"ERROR: {str(e)}",
            'success': False
        })

if __name__ == '__main__':
    print("STARTING: AI Manager Assistant...")
    print("API Key:", "Loaded" if GROQ_API_KEY and GROQ_API_KEY != "your_actual_groq_api_key_here" else "Not found")
    print("Web app available at: http://localhost:5000")
    app.run(debug=FLASK_DEBUG)