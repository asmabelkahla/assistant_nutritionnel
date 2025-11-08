import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import json
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI

# Configuration de la page
st.set_page_config(
    page_title="FitLife - Assistant Nutritionnel IA",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration OpenAI
try:
    _openai_key = st.secrets["OPENAI_API_KEY"]
    if not isinstance(_openai_key, str) or not _openai_key.strip():
        raise ValueError("Invalid API key format")
    openai_client = OpenAI(api_key=_openai_key.strip())
except (KeyError, ValueError, Exception) as e:
    openai_client = None
    st.warning("⚠️ OpenAI non configuré. Certaines fonctionnalités seront limitées.")
    st.info("Pour activer toutes les fonctionnalités, ajoutez votre clé API OpenAI dans les secrets de l'application avec la clé 'OPENAI_API_KEY'.")

# CSS personnalisé
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #FF6B35;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 16px rgba(0,0,0,0.2);
        transition: transform 0.3s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
    }
    .food-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #f0f2f6;
        margin: 0.5rem 0;
        transition: all 0.3s;
    }
    .food-card:hover {
        border-color: #FF6B35;
        box-shadow: 0 4px 8px rgba(255,107,53,0.2);
    }
    .recommendation-badge {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .stButton>button {
        background: linear-gradient(135deg, #FF6B35 0%, #E55A2B 100%);
        color: white;
        border-radius: 25px;
        padding: 0.6rem 2rem;
        font-weight: bold;
        border: none;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(255,107,53,0.3);
    }
</style>
""", unsafe_allow_html=True)

# Initialisation de la session
if 'profile' not in st.session_state:
    st.session_state.profile = None
if 'nutritional_needs' not in st.session_state:
    st.session_state.nutritional_needs = None
if 'weight_history' not in st.session_state:
    st.session_state.weight_history = []
if 'meal_plan' not in st.session_state:
    st.session_state.meal_plan = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'favorite_foods' not in st.session_state:
    st.session_state.favorite_foods = []
if 'daily_intake' not in st.session_state:
    st.session_state.daily_intake = []

# Classe pour les calculs nutritionnels
class NutritionalCalculator:
    @staticmethod
    def calculate_bmr(weight, height, age, sex):
        """Calcul du métabolisme de base (Mifflin-St Jeor)"""
        if sex == 'Homme':
            bmr = (10 * weight) + (6.25 * height) - (5 * age) + 5
        else:
            bmr = (10 * weight) + (6.25 * height) - (5 * age) - 161
        return round(bmr, 2)
    
    @staticmethod
    def calculate_tdee(bmr, activity_level):
        """Calcul de la dépense énergétique totale"""
        activity_factors = {
            'Sédentaire': 1.2,
            'Légèrement actif': 1.375,
            'Modérément actif': 1.55,
            'Très actif': 1.725,
            'Extrêmement actif': 1.9
        }
        return round(bmr * activity_factors[activity_level], 2)
    
    @staticmethod
    def calculate_target_calories(tdee, goal):
        """Ajustement selon l'objectif"""
        adjustments = {
            'Perte de poids': 0.85,
            'Maintien': 1.0,
            'Prise de masse': 1.15
        }
        return round(tdee * adjustments[goal], 2)
    
    @staticmethod
    def calculate_macros(calories, weight, goal):
        """Répartition des macronutriments"""
        if goal == 'Prise de masse':
            proteins = weight * 2.0
        else:
            proteins = weight * 1.8
        
        proteins_cal = proteins * 4
        fats_cal = calories * 0.25
        fats = fats_cal / 9
        carbs_cal = calories - proteins_cal - fats_cal
        carbs = carbs_cal / 4
        
        return {
            'proteins': round(proteins, 1),
            'carbs': round(carbs, 1),
            'fats': round(fats, 1),
            'proteins_cal': round(proteins_cal, 1),
            'carbs_cal': round(carbs_cal, 1),
            'fats_cal': round(fats_cal, 1)
        }
    
    @staticmethod
    def estimate_duration(current_weight, target_weight, goal):
        """Estimation de la durée pour atteindre l'objectif"""
        weight_diff = abs(current_weight - target_weight)
        
        if goal == 'Perte de poids':
            weeks = weight_diff / 0.75
        elif goal == 'Prise de masse':
            weeks = weight_diff / 0.375
        else:
            return 0
        
        return round(weeks, 1)

# Classe de recommandation AI
class FoodRecommendationEngine:
    def __init__(self, food_df):
        self.food_df = food_df
        self.scaler = StandardScaler()
        self._prepare_features()
    
    def _prepare_features(self):
        """Prépare les features pour le système de recommandation"""
        # Colonnes nutritionnelles pour la similarité
        self.nutrition_cols = [
            'Caloric Value', 'Fat', 'Saturated Fats', 'Carbohydrates', 
            'Sugars', 'Protein', 'Dietary Fiber', 'Sodium'
        ]
        
        # Normalisation des features
        self.food_df['nutrition_features'] = self.food_df[self.nutrition_cols].apply(
            lambda x: x.tolist(), axis=1
        )
        
        # Matrice de features normalisée
        nutrition_matrix = self.food_df[self.nutrition_cols].fillna(0)
        self.features_scaled = self.scaler.fit_transform(nutrition_matrix)
        
    def recommend_foods(self, target_calories, target_protein, target_carbs, 
                       target_fats, goal, n_recommendations=10, 
                       preferences=None, exclude_foods=None):
        """
        Recommande des aliments basés sur les besoins nutritionnels
        """
        # Créer un profil cible
        target_profile = np.array([
            target_calories / 100,  # Normaliser par portion de 100g
            target_fats / 100,
            target_fats * 0.3 / 100,  # Saturated fats estimate
            target_carbs / 100,
            target_carbs * 0.2 / 100,  # Sugars estimate
            target_protein / 100,
            25 / 100,  # Fiber target
            2000 / 100  # Sodium limit
        ]).reshape(1, -1)
        
        target_scaled = self.scaler.transform(target_profile)
        
        # Calculer la similarité
        similarities = cosine_similarity(target_scaled, self.features_scaled)[0]
        
        # Appliquer des pondérations selon l'objectif
        if goal == 'Prise de masse':
            # Favoriser les aliments riches en protéines
            protein_boost = self.food_df['Protein'].fillna(0) / self.food_df['Protein'].max()
            similarities = similarities * (1 + protein_boost * 0.5)
        elif goal == 'Perte de poids':
            # Favoriser les aliments faibles en calories et riches en fibres
            calorie_penalty = 1 - (self.food_df['Caloric Value'].fillna(0) / self.food_df['Caloric Value'].max())
            fiber_boost = self.food_df['Dietary Fiber'].fillna(0) / self.food_df['Dietary Fiber'].max()
            similarities = similarities * (1 + calorie_penalty * 0.3 + fiber_boost * 0.2)
        
        # Filtrer selon les préférences
        filtered_indices = np.arange(len(self.food_df))
        
        if preferences and 'diet_type' in preferences:
            # Appliquer les filtres de régime (à implémenter selon vos données)
            pass
        
        if exclude_foods:
            # Exclure certains aliments
            filtered_indices = [i for i in filtered_indices 
                              if self.food_df.iloc[i]['food'] not in exclude_foods]
        
        # Obtenir les meilleurs matchs
        top_indices = np.argsort(similarities[filtered_indices])[-n_recommendations:][::-1]
        recommended_foods = self.food_df.iloc[filtered_indices[top_indices]].copy()
        recommended_foods['similarity_score'] = similarities[filtered_indices[top_indices]]
        
        return recommended_foods
    
    def generate_meal_suggestions(self, meal_calories, meal_protein, 
                                 meal_carbs, meal_fats, goal, 
                                 meal_type='lunch'):
        """
        Génère des suggestions de repas complets
        """
        # Répartition approximative pour un repas équilibré
        main_dish_ratio = 0.5
        side_dish_ratio = 0.3
        vegetable_ratio = 0.2
        
        recommendations = {
            'main': self.recommend_foods(
                meal_calories * main_dish_ratio,
                meal_protein * 0.6,
                meal_carbs * 0.3,
                meal_fats * 0.4,
                goal,
                n_recommendations=5
            ),
            'side': self.recommend_foods(
                meal_calories * side_dish_ratio,
                meal_protein * 0.2,
                meal_carbs * 0.6,
                meal_fats * 0.3,
                goal,
                n_recommendations=5
            ),
            'vegetable': self.recommend_foods(
                meal_calories * vegetable_ratio,
                meal_protein * 0.2,
                meal_carbs * 0.1,
                meal_fats * 0.3,
                goal,
                n_recommendations=5
            )
        }
        
        return recommendations

# Fonction pour charger les données alimentaires
@st.cache_data(ttl=3600)  # Cache for 1 hour
def load_food_data():
    """Charge le dataset alimentaire complet"""
    try:
        # Charger tous les fichiers de données
        dfs = []
        for i in range(1, 6):
            file_path = f"data-nutrition/FINAL FOOD DATASET/FOOD-DATA-GROUP{i}.csv"
            try:
                df = pd.read_csv(file_path)
                dfs.append(df)
            except Exception as e:
                st.error(f"Erreur lors du chargement du fichier {file_path}: {str(e)}")
                continue
        
        if not dfs:
            raise Exception("Aucun fichier de données n'a pu être chargé")
        
        combined_df = pd.concat(dfs, ignore_index=True)
        
        # Nettoyer les données
        combined_df = combined_df.dropna(subset=['food'])
        combined_df = combined_df.fillna(0)
        
        # Force garbage collection after loading large datasets
        import gc
        gc.collect()
        
        return combined_df
        
    except Exception as e:
        st.error(f"Erreur lors du chargement des données : {str(e)}")
        # Dataset de fallback
        return pd.DataFrame({
            'food': ['Poulet grillé', 'Riz complet', 'Brocoli', 'Saumon', 'Œufs'],
            'Caloric Value': [165, 370, 34, 208, 155],
            'Protein': [31, 7.9, 2.8, 20, 13],
            'Carbohydrates': [0, 77, 6.6, 0, 1.1],
            'Fat': [3.6, 2.9, 0.4, 13, 11],
            'Dietary Fiber': [0, 3.5, 2.6, 0, 0],
            'Saturated Fats': [1.0, 0.6, 0.1, 3.0, 3.5],
            'Monounsaturated Fats': [1.2, 1.0, 0.1, 4.0, 4.0],
            'Polyunsaturated Fats': [0.8, 1.0, 0.2, 4.5, 1.9],
            'Sugars': [0, 0.8, 1.7, 0, 0.6],
            'Cholesterol': [85, 0, 0, 55, 373],
            'Sodium': [74, 7, 33, 59, 124],
            'Water': [65, 12, 89, 69, 76],
            'Vitamin A': [21, 0, 623, 40, 520],
            'Vitamin B1': [0.07, 0.4, 0.07, 0.2, 0.04],
            'Vitamin B11': [9, 8, 63, 26, 44],
            'Vitamin B12': [0.3, 0, 0, 3.2, 0.9],
            'Vitamin B2': [0.12, 0.05, 0.12, 0.4, 0.46],
            'Vitamin B3': [11, 5.1, 0.6, 8.5, 0.07],
            'Vitamin B5': [1.0, 1.5, 0.6, 1.9, 1.4],
            'Vitamin B6': [0.6, 0.5, 0.2, 0.9, 0.17],
            'Vitamin C': [0, 0, 89, 0, 0],
            'Vitamin D': [0, 0, 0, 11, 2],
            'Vitamin E': [0.3, 0.1, 0.8, 3.6, 1.0],
            'Vitamin K': [0, 1.9, 102, 0.1, 0.3],
            'Calcium': [15, 23, 47, 12, 50],
            'Copper': [0.05, 0.2, 0.05, 0.3, 0.07],
            'Iron': [1.0, 1.5, 0.7, 0.8, 1.2],
            'Magnesium': [29, 143, 21, 29, 10],
            'Manganese': [0.02, 3.7, 0.2, 0.02, 0.03],
            'Phosphorus': [228, 333, 66, 240, 172],
            'Potassium': [256, 268, 316, 363, 126],
            'Selenium': [27, 15, 2.5, 40, 31],
            'Zinc': [1.1, 2.0, 0.4, 0.6, 1.1],
            'Nutrition Density': [8.5, 7.2, 9.1, 8.8, 7.9]
        })

# Génération de plan avec OpenAI + Recommandations
def generate_ai_meal_plan(profile, needs, preferences, food_data, recommender):
    """Génère un plan alimentaire avec OpenAI et recommandations d'aliments réels"""
    
    if not openai_client:
        st.warning("OpenAI non configuré. Utilisation du moteur de recommandation seul.")
        return generate_recommendation_plan(profile, needs, preferences, recommender)
    
    try:
        # Obtenir des recommandations d'aliments
        recommended_foods = recommender.recommend_foods(
            needs['target_calories'],
            needs['macros']['proteins'],
            needs['macros']['carbs'],
            needs['macros']['fats'],
            profile['goal'],
            n_recommendations=30
        )
        
        # Créer une liste d'aliments disponibles
        food_list = recommended_foods['food'].tolist()[:20]
        
        prompt = f"""En tant que nutritionniste expert, crée un plan alimentaire détaillé pour une semaine.

PROFIL CLIENT:
- Objectif: {profile['goal']}
- Calories quotidiennes: {needs['target_calories']:.0f} kcal
- Protéines: {needs['macros']['proteins']:.0f}g
- Glucides: {needs['macros']['carbs']:.0f}g
- Lipides: {needs['macros']['fats']:.0f}g
- Régime: {', '.join(preferences.get('diet_type', ['Omnivore']))}
- Nombre de repas/jour: {preferences.get('meals_per_day', 4)}

ALIMENTS RECOMMANDÉS DISPONIBLES:
{', '.join(food_list[:15])}

INSTRUCTIONS:
1. Créer un plan pour {preferences.get('variety', 7)} jours
2. Utiliser PRIORITAIREMENT les aliments de la liste recommandée
3. Chaque repas doit inclure:
   - Nom du repas
   - Liste des aliments avec quantités précises en grammes
   - Valeurs nutritionnelles (calories, protéines, glucides, lipides)
4. Respecter les totaux quotidiens de macronutriments
5. Varier les repas chaque jour

Format JSON attendu:
{{
  "Lundi": {{
    "Petit-déjeuner": {{
      "aliments": ["aliment 1 (Xg)", "aliment 2 (Xg)", ...],
      "calories": X,
      "proteines": X,
      "glucides": X,
      "lipides": X
    }},
    ...
  }},
  ...
}}"""

        completion = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "Tu es un nutritionniste expert qui crée des plans alimentaires personnalisés et réalistes."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=3000,
            temperature=0.7
        )
        
        response = completion.choices[0].message.content
        
        # Nettoyer et parser la réponse
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        if response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]
        
        meal_plan = json.loads(response.strip())
        return meal_plan
        
    except Exception as e:
        st.error(f"Erreur génération IA: {str(e)}")
        return generate_recommendation_plan(profile, needs, preferences, recommender)

def generate_recommendation_plan(profile, needs, preferences, recommender):
    """Plan de fallback basé uniquement sur les recommandations"""
    days = ['Lundi', 'Mardi', 'Mercredi', 'Jeudi', 'Vendredi', 'Samedi', 'Dimanche']
    meals_per_day = preferences.get('meals_per_day', 4)
    meal_names = ['Petit-déjeuner', 'Déjeuner', 'Collation', 'Dîner', 'Collation 2', 'Souper'][:meals_per_day]
    
    # Répartition des calories par repas
    meal_calorie_ratios = {
        'Petit-déjeuner': 0.25,
        'Déjeuner': 0.35,
        'Collation': 0.10,
        'Dîner': 0.30,
        'Collation 2': 0.10,
        'Souper': 0.20
    }
    
    plan = {}
    target_cal = needs['target_calories']
    target_prot = needs['macros']['proteins']
    target_carbs = needs['macros']['carbs']
    target_fats = needs['macros']['fats']
    
    for day in days[:preferences.get('variety', 7)]:
        plan[day] = {}
        
        for meal_name in meal_names:
            ratio = meal_calorie_ratios.get(meal_name, 0.25)
            meal_cal = target_cal * ratio
            meal_prot = target_prot * ratio
            meal_carbs = target_carbs * ratio
            meal_fats = target_fats * ratio
            
            # Obtenir des recommandations pour ce repas
            suggestions = recommender.generate_meal_suggestions(
                meal_cal, meal_prot, meal_carbs, meal_fats,
                profile['goal'], meal_name.lower()
            )
            
            # Sélectionner des aliments
            selected_foods = []
            total_cal = 0
            
            for category in ['main', 'side', 'vegetable']:
                if not suggestions[category].empty:
                    food = suggestions[category].iloc[0]
                    portion_size = min(150, meal_cal * 0.4 / food['Caloric Value'] * 100)
                    selected_foods.append(f"{food['food']} ({portion_size:.0f}g)")
                    total_cal += food['Caloric Value'] * portion_size / 100
            
            plan[day][meal_name] = {
                'aliments': selected_foods,
                'calories': int(total_cal),
                'proteines': int(meal_prot),
                'glucides': int(meal_carbs),
                'lipides': int(meal_fats)
            }
    
    return plan

# Charger les données et initialiser le recommender
food_data = load_food_data()
recommender = FoodRecommendationEngine(food_data)

# Sidebar - Navigation
st.sidebar.markdown("# 🥗 FitLife AI Nutrition")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Accueil", "👤 Profil", "📊 Dashboard", 
     "🍽️ Plan IA", "💬 Assistant", "📈 Suivi", 
     "📚 Base Aliments", "🎯 Recommandations"]
)

st.sidebar.markdown("---")
if st.session_state.profile:
    st.sidebar.success("✅ Profil configuré")
    st.sidebar.info(f"**Objectif:** {st.session_state.profile['goal']}")
    
    # Stats rapides
    if st.session_state.nutritional_needs:
        st.sidebar.metric("Calories/jour", 
                         f"{st.session_state.nutritional_needs['target_calories']:.0f}")
        st.sidebar.metric("Protéines", 
                         f"{st.session_state.nutritional_needs['macros']['proteins']:.0f}g")
else:
    st.sidebar.warning("⚠️ Configurez votre profil")

# PAGE: ACCUEIL
if page == "🏠 Accueil":
    st.markdown('<h1 class="main-header">🥗 Assistant Nutritionnel IA - FitLife</h1>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h2>🤖</h2>
            <h3>IA Avancée</h3>
            <p>Recommandations personnalisées basées sur l'apprentissage automatique</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h2>📊</h2>
            <h3>Analyse Dynamique</h3>
            <p>Ajustement en temps réel selon vos progressions</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h2>🎯</h2>
            <h3>Base Complète</h3>
            <p>{len(food_data)} aliments avec données nutritionnelles détaillées</p>
        </div>
        """.replace('{len(food_data)}', str(len(food_data))), unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ## 🚀 Système de Recommandation Intelligent
        
        Notre plateforme utilise des algorithmes d'apprentissage automatique pour :
        
        ### 🎯 Recommandations Personnalisées
        - **Analyse de similarité** : Compare vos besoins avec notre base de données
        - **Optimisation des macros** : Sélection d'aliments optimaux pour vos objectifs
        - **Apprentissage continu** : S'améliore avec vos préférences
        
        ### 💡 Fonctionnalités Dynamiques
        - ✅ Plans alimentaires adaptatifs
        - ✅ Suggestions en temps réel
        - ✅ Analyse nutritionnelle complète
        - ✅ Suivi de progression intelligent
        - ✅ Alertes et recommandations proactives
        """)
    
    with col2:
        st.markdown("### 📊 Statistiques de la Base")
        st.metric("Total aliments", len(food_data))
        st.metric("Catégories", food_data['food'].nunique())
        st.metric("Vitamines suivies", 13)
        st.metric("Minéraux suivis", 9)
    
    if not st.session_state.profile:
        st.warning("⚠️ Configurez votre profil pour commencer!")
        if st.button("🚀 Démarrer maintenant", use_container_width=True):
            st.rerun()

# PAGE: PROFIL (identique mais plus compact)
elif page == "👤 Profil":
    st.markdown('<h1 class="main-header">👤 Configuration du Profil</h1>', unsafe_allow_html=True)
    
    with st.form("profile_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            weight = st.number_input("Poids actuel (kg)", 30.0, 200.0, 70.0, 0.1)
            height = st.number_input("Taille (cm)", 120, 220, 170, 1)
            age = st.number_input("Âge", 15, 100, 25, 1)
        
        with col2:
            sex = st.selectbox("Sexe", ["Homme", "Femme"])
            target_weight = st.number_input("Poids cible (kg)", 30.0, 200.0, 65.0, 0.1)
            goal = st.selectbox("Objectif", ["Perte de poids", "Maintien", "Prise de masse"])
        
        activity_level = st.select_slider(
            "Niveau d'activité",
            options=['Sédentaire', 'Légèrement actif', 'Modérément actif', 'Très actif', 'Extrêmement actif'],
            value='Modérément actif'
        )
        
        col1, col2 = st.columns(2)
        with col1:
            diet_type = st.multiselect(
                "Régime",
                ["Omnivore", "Végétarien", "Végétalien", "Sans gluten", "Sans lactose"],
                default=["Omnivore"]
            )
        with col2:
            allergies = st.text_area("Allergies", placeholder="Ex: Arachides...")
        
        if st.form_submit_button("💾 Enregistrer", use_container_width=True):
            calc = NutritionalCalculator()
            bmr = calc.calculate_bmr(weight, height, age, sex)
            tdee = calc.calculate_tdee(bmr, activity_level)
            target_calories = calc.calculate_target_calories(tdee, goal)
            macros = calc.calculate_macros(target_calories, weight, goal)
            duration = calc.estimate_duration(weight, target_weight, goal)
            
            st.session_state.profile = {
                'weight': weight, 'height': height, 'age': age, 'sex': sex,
                'target_weight': target_weight, 'goal': goal,
                'activity_level': activity_level, 'diet_type': diet_type,
                'allergies': allergies, 'created_at': datetime.now()
            }
            
            st.session_state.nutritional_needs = {
                'bmr': bmr, 'tdee': tdee, 'target_calories': target_calories,
                'macros': macros, 'duration': duration
            }
            
            st.success("✅ Profil enregistré avec succès!")
            st.balloons()
            st.rerun()

# PAGE: DASHBOARD
elif page == "📊 Dashboard":
    st.markdown('<h1 class="main-header">📊 Tableau de Bord Nutritionnel</h1>', unsafe_allow_html=True)
    
    if not st.session_state.profile:
        st.warning("⚠️ Configurez votre profil d'abord")
    else:
        profile = st.session_state.profile
        needs = st.session_state.nutritional_needs
        
        # Métriques principales
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("🔥 Calories/jour", f"{needs['target_calories']:.0f} kcal")
        with col2:
            st.metric("🥩 Protéines", f"{needs['macros']['proteins']:.0f}g")
        with col3:
            st.metric("🍚 Glucides", f"{needs['macros']['carbs']:.0f}g")
        with col4:
            st.metric("🥑 Lipides", f"{needs['macros']['fats']:.0f}g")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Répartition des Macronutriments")
            fig = go.Figure(data=[go.Pie(
                labels=['Protéines', 'Glucides', 'Lipides'],
                values=[
                    needs['macros']['proteins_cal'],
                    needs['macros']['carbs_cal'],
                    needs['macros']['fats_cal']
                ],
                hole=.4,
                marker_colors=['#FF6B6B', '#4ECDC4', '#FFE66D'],
                textinfo='label+percent',
                textfont_size=14
            )])
            fig.update_layout(height=400, showlegend=True)
            st.plotly_chart(fig, use_container_width=True, key="dashboard_pie")
        
        with col2:
            st.markdown("### 📈 Objectif de Poids")
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=profile['weight'],
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Poids Actuel (kg)", 'font': {'size': 20}},
                delta={'reference': profile['target_weight'], 'increasing': {'color': "red"}, 'decreasing': {'color': "green"}},
                gauge={
                    'axis': {'range': [None, max(profile['weight'], profile['target_weight']) + 10]},
                    'bar': {'color': "#FF6B35"},
                    'steps': [
                        {'range': [0, profile['target_weight']], 'color': "lightgray"}
                    ],
                    'threshold': {
                        'line': {'color': "green", 'width': 4},
                        'thickness': 0.75,
                        'value': profile['target_weight']
                    }
                }
            ))
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True, key="dashboard_gauge")
        
        # Recommandations dynamiques
        st.markdown("---")
        st.markdown("### 🎯 Recommandations Personnalisées du Jour")
        
        recommendations = recommender.recommend_foods(
            needs['target_calories'],
            needs['macros']['proteins'],
            needs['macros']['carbs'],
            needs['macros']['fats'],
            profile['goal'],
            n_recommendations=6
        )
        
        cols = st.columns(3)
        for idx, (_, food) in enumerate(recommendations.iterrows()):
            with cols[idx % 3]:
                st.markdown(f"""
                <div class="food-card">
                    <h4>🍽️ {food['food']}</h4>
                    <span class="recommendation-badge">Score: {food['similarity_score']:.2f}</span>
                    <p><strong>Pour 100g:</strong></p>
                    <ul style="font-size: 0.9rem;">
                        <li>🔥 {food['Caloric Value']:.0f} kcal</li>
                        <li>🥩 {food['Protein']:.1f}g protéines</li>
                        <li>🍚 {food['Carbohydrates']:.1f}g glucides</li>
                        <li>🥑 {food['Fat']:.1f}g lipides</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
                
                if st.button(f"➕ Ajouter", key=f"add_rec_{idx}"):
                    if food['food'] not in st.session_state.favorite_foods:
                        st.session_state.favorite_foods.append(food['food'])
                        st.success(f"✅ {food['food']} ajouté aux favoris!")

# PAGE: PLAN IA
elif page == "🍽️ Plan IA":
    st.markdown('<h1 class="main-header">🍽️ Générateur de Plan IA</h1>', unsafe_allow_html=True)
    
    if not st.session_state.profile:
        st.warning("⚠️ Configurez votre profil d'abord")
    else:
        st.markdown("""
        ### 🤖 Génération Intelligente de Plan Alimentaire
        
        Notre IA combine OpenAI GPT et un moteur de recommandation ML pour créer 
        un plan optimal basé sur votre profil et notre base de données alimentaire.
        """)
        
        with st.form("meal_plan_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                meals_per_day = st.slider("Repas/jour", 3, 6, 4)
                budget = st.selectbox("Budget", ["Économique", "Moyen", "Élevé"])
            
            with col2:
                prep_time = st.selectbox("Temps prep", ["Rapide (<30min)", "Moyen (30-60min)", "Élaboré (>60min)"])
                variety = st.slider("Jours différents", 1, 7, 7)
            
            generate = st.form_submit_button("🎨 Générer avec IA", use_container_width=True)
            
            if generate:
                with st.spinner("🤖 L'IA génère votre plan personnalisé..."):
                    preferences = {
                        'meals_per_day': meals_per_day,
                        'budget': budget,
                        'prep_time': prep_time,
                        'variety': variety,
                        'diet_type': st.session_state.profile.get('diet_type', []),
                        'allergies': st.session_state.profile.get('allergies', '')
                    }
                    
                    meal_plan = generate_ai_meal_plan(
                        st.session_state.profile,
                        st.session_state.nutritional_needs,
                        preferences,
                        food_data,
                        recommender
                    )
                    
                    st.session_state.meal_plan = meal_plan
                    st.success("✅ Plan généré avec succès!")
                    st.balloons()
        
        # Affichage du plan
        if st.session_state.meal_plan:
            st.markdown("---")
            st.markdown("### 📅 Votre Plan Alimentaire Personnalisé")
            
            # Sélecteur de jour
            days = list(st.session_state.meal_plan.keys())
            selected_day = st.selectbox("Sélectionnez un jour", days)
            
            if selected_day in st.session_state.meal_plan:
                day_meals = st.session_state.meal_plan[selected_day]
                
                # Totaux du jour
                total_cal = sum([meal.get('calories', 0) for meal in day_meals.values()])
                total_prot = sum([meal.get('proteines', 0) for meal in day_meals.values()])
                total_carbs = sum([meal.get('glucides', 0) for meal in day_meals.values()])
                total_fats = sum([meal.get('lipides', 0) for meal in day_meals.values()])
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Calories", f"{total_cal:.0f} kcal")
                with col2:
                    st.metric("Total Protéines", f"{total_prot:.0f}g")
                with col3:
                    st.metric("Total Glucides", f"{total_carbs:.0f}g")
                with col4:
                    st.metric("Total Lipides", f"{total_fats:.0f}g")
                
                st.markdown("---")
                
                # Afficher les repas
                for meal_name, meal_data in day_meals.items():
                    with st.expander(f"🍽️ {meal_name}", expanded=True):
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            st.markdown("**🥘 Aliments:**")
                            for aliment in meal_data.get('aliments', []):
                                st.markdown(f"- {aliment}")
                        
                        with col2:
                            st.markdown("**📊 Valeurs nutritionnelles:**")
                            st.markdown(f"- 🔥 {meal_data.get('calories', 0)} kcal")
                            st.markdown(f"- 🥩 {meal_data.get('proteines', 0)}g protéines")
                            st.markdown(f"- 🍚 {meal_data.get('glucides', 0)}g glucides")
                            st.markdown(f"- 🥑 {meal_data.get('lipides', 0)}g lipides")
            
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            with col1:
                if st.button("🔄 Régénérer", use_container_width=True):
                    st.session_state.meal_plan = None
                    st.rerun()
            with col2:
                if st.button("📄 Exporter PDF", use_container_width=True):
                    st.info("📄 Export PDF en cours de développement")
            with col3:
                if st.button("💾 Sauvegarder", use_container_width=True):
                    st.success("✅ Plan sauvegardé!")

# PAGE: ASSISTANT IA
elif page == "💬 Assistant":
    st.markdown('<h1 class="main-header">💬 Assistant IA Nutritionnel</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🤖 Assistant Intelligent avec Contexte
    
    Posez vos questions - l'IA connaît votre profil et peut accéder à notre base alimentaire.
    """)
    
    # Quick actions
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🍳 Petit-déj protéiné", use_container_width=True):
            question = "Suggère-moi 3 idées de petit-déjeuner riches en protéines adaptées à mon objectif"
            st.session_state.chat_history.append({"role": "user", "content": question})
    with col2:
        if st.button("🏋️ Post-entraînement", use_container_width=True):
            question = "Que dois-je manger après mon entraînement pour optimiser la récupération?"
            st.session_state.chat_history.append({"role": "user", "content": question})
    with col3:
        if st.button("📊 Analyser aliment", use_container_width=True):
            question = "Analyse les bienfaits nutritionnels du saumon pour mon objectif"
            st.session_state.chat_history.append({"role": "user", "content": question})
    
    st.markdown("---")
    
    # Historique du chat
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #E3F2FD 0%, #BBDEFB 100%); 
                            padding: 1rem; border-radius: 15px; margin: 0.5rem 0; 
                            margin-left: 20%; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                    <strong>👤 Vous:</strong> {msg["content"]}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #F5F5F5 0%, #E0E0E0 100%); 
                            padding: 1rem; border-radius: 15px; margin: 0.5rem 0; 
                            margin-right: 20%; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                    <strong>🤖 Assistant:</strong> {msg["content"]}
                </div>
                """, unsafe_allow_html=True)
    
    # Input zone
    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input("💬 Votre question...", key="chat_input", label_visibility="collapsed")
    with col2:
        send = st.button("📤", use_container_width=True)
    
    if send and user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        
        with st.spinner("🤖 Réflexion..."):
            if openai_client and st.session_state.profile:
                try:
                    # Préparer le contexte
                    profile = st.session_state.profile
                    needs = st.session_state.nutritional_needs
                    
                    # Obtenir des aliments pertinents
                    relevant_foods = recommender.recommend_foods(
                        needs['target_calories'],
                        needs['macros']['proteins'],
                        needs['macros']['carbs'],
                        needs['macros']['fats'],
                        profile['goal'],
                        n_recommendations=10
                    )
                    
                    food_context = "\n".join([
                        f"- {row['food']}: {row['Caloric Value']:.0f}kcal, "
                        f"{row['Protein']:.1f}g prot, {row['Carbohydrates']:.1f}g carbs, {row['Fat']:.1f}g lipides"
                        for _, row in relevant_foods.head(5).iterrows()
                    ])
                    
                    context = f"""PROFIL UTILISATEUR:
- Objectif: {profile['goal']}
- Calories quotidiennes: {needs['target_calories']:.0f} kcal
- Protéines: {needs['macros']['proteins']:.0f}g
- Glucides: {needs['macros']['carbs']:.0f}g
- Lipides: {needs['macros']['fats']:.0f}g
- Régime: {', '.join(profile.get('diet_type', []))}

ALIMENTS RECOMMANDÉS:
{food_context}

Question: {user_input}"""

                    completion = openai_client.chat.completions.create(
                        model="gpt-3.5-turbo",
                        messages=[
                            {"role": "system", "content": "Tu es un nutritionniste expert. Donne des réponses précises, pratiques et personnalisées basées sur le profil fourni."},
                            {"role": "user", "content": context}
                        ],
                        max_tokens=500,
                        temperature=0.7
                    )
                    
                    response = completion.choices[0].message.content
                    
                except Exception as e:
                    response = f"Erreur: {str(e)}"
            else:
                response = "⚠️ OpenAI non configuré ou profil manquant. Configurez votre profil et ajoutez OPENAI_API_KEY dans les secrets."
            
            st.session_state.chat_history.append({"role": "assistant", "content": response})
        
        st.rerun()
    
    if st.session_state.chat_history:
        if st.button("🗑️ Effacer l'historique", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

# PAGE: SUIVI POIDS (version compacte)
elif page == "📈 Suivi":
    st.markdown('<h1 class="main-header">📈 Suivi de Poids Dynamique</h1>', unsafe_allow_html=True)
    
    if not st.session_state.profile:
        st.warning("⚠️ Configurez votre profil")
    else:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            with st.form("weight_form"):
                col_a, col_b = st.columns(2)
                with col_a:
                    weight_date = st.date_input("Date", datetime.now())
                    weight_val = st.number_input("Poids (kg)", 30.0, 200.0, 
                                                 st.session_state.profile['weight'], 0.1)
                with col_b:
                    notes = st.text_area("Notes", placeholder="Ressenti...")
                
                if st.form_submit_button("💾 Enregistrer", use_container_width=True):
                    st.session_state.weight_history.append({
                        'date': weight_date,
                        'weight': weight_val,
                        'notes': notes
                    })
                    st.success(f"✅ {weight_val} kg enregistré")
                    st.balloons()
        
        with col2:
            if st.session_state.weight_history:
                latest = st.session_state.weight_history[-1]['weight']
                initial = st.session_state.profile['weight']
                target = st.session_state.profile['target_weight']
                
                progress = abs(initial - latest)
                total = abs(initial - target)
                pct = (progress / total * 100) if total > 0 else 0
                
                st.metric("Dernier poids", f"{latest:.1f} kg", f"{latest - initial:+.1f} kg")
                st.progress(min(pct / 100, 1.0))
                st.caption(f"**{pct:.1f}%** de l'objectif")
        
        # Graphique
        if st.session_state.weight_history:
            st.markdown("---")
            
            dates = [e['date'] for e in st.session_state.weight_history]
            weights = [e['weight'] for e in st.session_state.weight_history]
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=dates, y=weights,
                mode='lines+markers',
                name='Poids',
                line=dict(color='#FF6B35', width=3),
                marker=dict(size=10)
            ))
            
            fig.add_trace(go.Scatter(
                x=[dates[0], dates[-1]],
                y=[target, target],
                mode='lines',
                name='Objectif',
                line=dict(color='green', dash='dash')
            ))
            
            fig.update_layout(
                title="📈 Évolution du Poids",
                xaxis_title="Date",
                yaxis_title="Poids (kg)",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)

# PAGE: BASE ALIMENTAIRE
elif page == "📚 Base Aliments":
    st.markdown('<h1 class="main-header">📚 Base de Données Alimentaire</h1>', unsafe_allow_html=True)
    
    st.markdown(f"### 🔍 Explorez {len(food_data)} aliments avec données complètes")
    
    # Filtres avancés
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        search = st.text_input("🔍 Rechercher", placeholder="Nom d'aliment...")
    with col2:
        sort_by = st.selectbox("Trier par", 
                               ["Nutrition Density", "Caloric Value", "Protein", "Carbohydrates", "Fat"])
    with col3:
        min_protein = st.slider("Protéines min (g)", 0, 50, 0)
    with col4:
        max_calories = st.slider("Calories max", 0, 1000, 1000)
    
    # Filtrage
    filtered = food_data.copy()
    
    if search:
        filtered = filtered[filtered['food'].str.contains(search, case=False, na=False)]
    
    filtered = filtered[
        (filtered['Protein'] >= min_protein) &
        (filtered['Caloric Value'] <= max_calories)
    ]
    
    filtered = filtered.sort_values(sort_by, ascending=False)
    
    st.markdown(f"### 📊 {len(filtered)} aliments trouvés")
    
    # Affichage paginé
    items_per_page = 10
    total_pages = (len(filtered) - 1) // items_per_page + 1
    
    if total_pages > 0:
        page_num = st.number_input("Page", 1, total_pages, 1, label_visibility="collapsed")
        start_idx = (page_num - 1) * items_per_page
        end_idx = start_idx + items_per_page
        
        page_data = filtered.iloc[start_idx:end_idx]
        
        for idx, row in page_data.iterrows():
            with st.expander(f"🍽️ {row['food']} - {row['Caloric Value']:.0f} kcal/100g"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown("#### 📊 Macronutriments")
                    st.markdown(f"""
                    - 🔥 **Calories:** {row['Caloric Value']:.0f} kcal
                    - 🥩 **Protéines:** {row['Protein']:.1f}g
                    - 🍚 **Glucides:** {row['Carbohydrates']:.1f}g
                    - 🥑 **Lipides:** {row['Fat']:.1f}g
                    - 🌾 **Fibres:** {row['Dietary Fiber']:.1f}g
                    """)
                
                with col2:
                    st.markdown("#### 💊 Vitamines (sélection)")
                    st.markdown(f"""
                    - 🅰️ **Vit A:** {row['Vitamin A']:.1f}µg
                    - 🅱️ **Vit B12:** {row['Vitamin B12']:.2f}µg
                    - 🍊 **Vit C:** {row['Vitamin C']:.1f}mg
                    - ☀️ **Vit D:** {row['Vitamin D']:.1f}µg
                    - 🥜 **Vit E:** {row['Vitamin E']:.1f}mg
                    """)
                
                with col3:
                    st.markdown("#### ⚗️ Minéraux (sélection)")
                    st.markdown(f"""
                    - 🦴 **Calcium:** {row['Calcium']:.0f}mg
                    - 🩸 **Fer:** {row['Iron']:.1f}mg
                    - 💪 **Magnésium:** {row['Magnesium']:.0f}mg
                    - 🧂 **Sodium:** {row['Sodium']:.0f}mg
                    - ⚡ **Potassium:** {row['Potassium']:.0f}mg
                    """)
                
                # Score nutritionnel
                if pd.notna(row['Nutrition Density']):
                    density_score = float(row['Nutrition Density'])
                    # Ensure the progress value is between 0 and 1
                    progress_value = min(max(density_score / 10, 0.0), 1.0)
                    st.progress(progress_value)
                    st.caption(f"**Score nutritionnel:** {density_score:.1f}/10")
                
                # Actions
                col_a, col_b = st.columns(2)
                with col_a:
                    if st.button(f"⭐ Favoris", key=f"fav_{idx}"):
                        if row['food'] not in st.session_state.favorite_foods:
                            st.session_state.favorite_foods.append(row['food'])
                            st.success(f"✅ Ajouté aux favoris!")
                with col_b:
                    if st.button(f"➕ Ajouter au plan", key=f"add_{idx}"):
                        st.info(f"📝 {row['food']} ajouté au plan")
        
        # Stats de la page
        st.markdown("---")
        st.markdown("### 📈 Statistiques de la sélection")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Calories moy", f"{filtered['Caloric Value'].mean():.0f} kcal")
        with col2:
            st.metric("Protéines moy", f"{filtered['Protein'].mean():.1f}g")
        with col3:
            st.metric("Glucides moy", f"{filtered['Carbohydrates'].mean():.1f}g")
        with col4:
            st.metric("Lipides moy", f"{filtered['Fat'].mean():.1f}g")

# PAGE: RECOMMANDATIONS
elif page == "🎯 Recommandations":
    st.markdown('<h1 class="main-header">🎯 Recommandations Intelligentes</h1>', unsafe_allow_html=True)
    
    if not st.session_state.profile:
        st.warning("⚠️ Configurez votre profil pour des recommandations personnalisées")
    else:
        profile = st.session_state.profile
        needs = st.session_state.nutritional_needs
        
        st.markdown("""
        ### 🤖 Système de Recommandation ML
        
        Basé sur l'analyse de similarité et l'optimisation des macronutriments.
        """)
        
        # Paramètres
        col1, col2 = st.columns(2)
        with col1:
            meal_type = st.selectbox("Type de repas", 
                                    ["Petit-déjeuner", "Déjeuner", "Collation", "Dîner"])
        with col2:
            n_recs = st.slider("Nombre de recommandations", 5, 20, 10)
        
        if st.button("🎯 Générer des recommandations", use_container_width=True):
            with st.spinner("🤖 Analyse en cours..."):
                # Calculer les besoins pour ce repas
                meal_ratios = {
                    "Petit-déjeuner": 0.25,
                    "Déjeuner": 0.35,
                    "Collation": 0.10,
                    "Dîner": 0.30
                }
                
                ratio = meal_ratios.get(meal_type, 0.25)
                meal_cal = needs['target_calories'] * ratio
                meal_prot = needs['macros']['proteins'] * ratio
                meal_carbs = needs['macros']['carbs'] * ratio
                meal_fats = needs['macros']['fats'] * ratio
                
                # Obtenir recommandations
                recommendations = recommender.recommend_foods(
                    meal_cal, meal_prot, meal_carbs, meal_fats,
                    profile['goal'],
                    n_recommendations=n_recs
                )
                
                st.success(f"✅ {len(recommendations)} aliments recommandés pour votre {meal_type}")
                
                # Afficher
                for idx, (_, food) in enumerate(recommendations.iterrows()):
                    with st.expander(f"#{idx+1} - {food['food']} (Score: {food['similarity_score']:.3f})"):
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.markdown("**Macros /100g:**")
                            st.markdown(f"- 🔥 {food['Caloric Value']:.0f} kcal")
                            st.markdown(f"- 🥩 {food['Protein']:.1f}g")
                            st.markdown(f"- 🍚 {food['Carbohydrates']:.1f}g")
                            st.markdown(f"- 🥑 {food['Fat']:.1f}g")
                        
                        with col2:
                            # Portion suggérée
                            if food['Caloric Value'] > 0:
                                suggested_portion = min(200, meal_cal * 0.4 / food['Caloric Value'] * 100)
                            else:
                                suggested_portion = 100  # Default portion if caloric value is 0
                            st.markdown(f"**Portion suggérée:** {suggested_portion:.0f}g")
                            portion_cal = food['Caloric Value'] * suggested_portion / 100
                            portion_prot = food['Protein'] * suggested_portion / 100
                            st.markdown(f"- 🔥 {portion_cal:.0f} kcal")
                            st.markdown(f"- 🥩 {portion_prot:.1f}g protéines")
                        
                        with col3:
                            st.markdown("**Score nutritionnel:**")
                            if pd.notna(food.get('Nutrition Density')):
                                # Ensure progress value is between 0 and 1
                                normalized_score = min(max(float(food['Nutrition Density']) / 10, 0.0), 1.0)
                                st.progress(normalized_score)
                                st.caption(f"{food['Nutrition Density']:.1f}/10")
                            
                            # Indicateurs
                            if food['Protein'] > 15:
                                st.success("💪 Riche en protéines")
                            if food['Dietary Fiber'] > 5:
                                st.success("🌾 Riche en fibres")
                            if food['Caloric Value'] < 100:
                                st.info("🔥 Faible en calories")
                        
                        if st.button(f"⭐ Ajouter aux favoris", key=f"fav_rec_{idx}"):
                            if food['food'] not in st.session_state.favorite_foods:
                                st.session_state.favorite_foods.append(food['food'])
                                st.success(f"✅ {food['food']} ajouté!")
        
        # Afficher favoris
        if st.session_state.favorite_foods:
            st.markdown("---")
            st.markdown("### ⭐ Mes Aliments Favoris")
            
            cols = st.columns(4)
            for idx, food_name in enumerate(st.session_state.favorite_foods):
                with cols[idx % 4]:
                    st.markdown(f"""
                    <div class="food-card">
                        <p><strong>{food_name}</strong></p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if st.button("❌", key=f"remove_fav_{idx}"):
                        st.session_state.favorite_foods.remove(food_name)
                        st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p><strong>🥗 FitLife - Assistant Intelligent Nutritionnel IA</strong></p>
    <p>Développé avec ❤️ par Asma Bélkahla & Monia Selleoui | Powered by OpenAI, ML & Streamlit</p>
    <p style='font-size: 0.9rem;'>🤖 Utilise l'apprentissage automatique et l'IA pour des recommandations personnalisées</p>
    <p style='font-size: 0.8rem;'>⚠️ Les conseils fournis sont à titre informatif. Consultez un professionnel de santé pour un suivi personnalisé.</p>
</div>
""", unsafe_allow_html=True)