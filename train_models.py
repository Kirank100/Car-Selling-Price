import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

# Algorithms
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor

# Load cleaned data
df = pd.read_csv('cleaned_cars.csv').dropna()
X = df.drop('SELLING_PRICE', axis=1)
y = df['SELLING_PRICE']

# Preprocessing Pipeline
cat_features = ['BRAND', 'TRANSMISSION__TYPE', 'OWNER_TYPE', 'FUEL_TYPE']
num_features = ['YEAR', 'KM_DRIVEN']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
])

# List of 5 Algorithms
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor(n_estimators=100),
    "Gradient Boosting": GradientBoostingRegressor(),
    "KNN Regressor": KNeighborsRegressor()
}

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

for name, model in models.items():
    # Create a pipeline that first preprocesses then trains
    clf = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', model)])
    clf.fit(X_train, y_train)
    score = clf.score(X_test, y_test)
    print(f"{name} R2 Score: {score:.4f}")

# Save the best model (e.g., Random Forest) for Streamlit
import joblib
best_model = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', models["Random Forest"])])
best_model.fit(X, y)
joblib.dump(best_model, 'car_model.pkl')
print("Best model saved as car_model.pkl")