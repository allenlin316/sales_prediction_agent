"""
Model Training and Hyperparameter Tuning Agent
"""
import pandas as pd
import numpy as np
import logging
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
import xgboost as xgb
import lightgbm as lgb
import joblib
import config

logging.basicConfig(level=config.LOG_LEVEL, format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)


class ModelTrainingAgent:
    """
    AI Agent for automated model training and hyperparameter tuning
    """

    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.best_params = None
        self.training_history = []

    def calculate_mape(self, y_true, y_pred):
        """Calculate Mean Absolute Percentage Error"""
        # Avoid division by zero
        mask = y_true != 0
        y_true_filtered = y_true[mask]
        y_pred_filtered = y_pred[mask]

        if len(y_true_filtered) == 0:
            return 0.0

        mape = np.mean(np.abs((y_true_filtered - y_pred_filtered) / y_true_filtered)) * 100
        return mape

    def mape_scorer(self, estimator, X, y):
        """Custom MAPE scorer for sklearn"""
        y_pred = estimator.predict(X)
        return -self.calculate_mape(y, y_pred)  # Negative because sklearn maximizes

    def train_xgboost(self, X_train, y_train, X_val, y_val):
        """Train XGBoost model with hyperparameter tuning"""
        logger.info("Training XGBoost model...")

        # Create time series cross-validation
        tscv = TimeSeriesSplit(n_splits=config.N_SPLITS)

        # Create base model
        base_model = xgb.XGBRegressor(
            random_state=config.RANDOM_STATE,
            tree_method='hist',
            objective='reg:squarederror'
        )

        # Randomized search for hyperparameter tuning
        random_search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=config.XGBOOST_PARAMS,
            n_iter=20,
            scoring=self.mape_scorer,
            cv=tscv,
            verbose=1,
            random_state=config.RANDOM_STATE,
            n_jobs=-1
        )

        # Fit the model
        random_search.fit(X_train, y_train)

        # Get best model
        best_model = random_search.best_estimator_

        # Evaluate on validation set
        val_pred = best_model.predict(X_val)
        val_mape = self.calculate_mape(y_val, val_pred)

        logger.info(f"XGBoost - Best params: {random_search.best_params_}")
        logger.info(f"XGBoost - Validation MAPE: {val_mape:.4f}%")

        self.training_history.append({
            'model': 'XGBoost',
            'params': random_search.best_params_,
            'val_mape': val_mape,
            'cv_score': -random_search.best_score_
        })

        return best_model, val_mape, random_search.best_params_

    def train_lightgbm(self, X_train, y_train, X_val, y_val):
        """Train LightGBM model with hyperparameter tuning"""
        logger.info("Training LightGBM model...")

        # Create time series cross-validation
        tscv = TimeSeriesSplit(n_splits=config.N_SPLITS)

        # Create base model
        base_model = lgb.LGBMRegressor(
            random_state=config.RANDOM_STATE,
            objective='regression',
            metric='mape',
            verbosity=-1
        )

        # Randomized search for hyperparameter tuning
        random_search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=config.LIGHTGBM_PARAMS,
            n_iter=20,
            scoring=self.mape_scorer,
            cv=tscv,
            verbose=1,
            random_state=config.RANDOM_STATE,
            n_jobs=-1
        )

        # Fit the model
        random_search.fit(X_train, y_train)

        # Get best model
        best_model = random_search.best_estimator_

        # Evaluate on validation set
        val_pred = best_model.predict(X_val)
        val_mape = self.calculate_mape(y_val, val_pred)

        logger.info(f"LightGBM - Best params: {random_search.best_params_}")
        logger.info(f"LightGBM - Validation MAPE: {val_mape:.4f}%")

        self.training_history.append({
            'model': 'LightGBM',
            'params': random_search.best_params_,
            'val_mape': val_mape,
            'cv_score': -random_search.best_score_
        })

        return best_model, val_mape, random_search.best_params_

    def train_random_forest(self, X_train, y_train, X_val, y_val):
        """Train Random Forest model"""
        logger.info("Training Random Forest model...")

        # Create time series cross-validation
        tscv = TimeSeriesSplit(n_splits=config.N_SPLITS)

        # Simplified param grid for Random Forest (faster training)
        rf_params = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }

        # Create base model
        base_model = RandomForestRegressor(
            random_state=config.RANDOM_STATE,
            n_jobs=-1
        )

        # Randomized search
        random_search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=rf_params,
            n_iter=10,
            scoring=self.mape_scorer,
            cv=tscv,
            verbose=1,
            random_state=config.RANDOM_STATE,
            n_jobs=-1
        )

        # Fit the model
        random_search.fit(X_train, y_train)

        # Get best model
        best_model = random_search.best_estimator_

        # Evaluate on validation set
        val_pred = best_model.predict(X_val)
        val_mape = self.calculate_mape(y_val, val_pred)

        logger.info(f"Random Forest - Best params: {random_search.best_params_}")
        logger.info(f"Random Forest - Validation MAPE: {val_mape:.4f}%")

        self.training_history.append({
            'model': 'RandomForest',
            'params': random_search.best_params_,
            'val_mape': val_mape,
            'cv_score': -random_search.best_score_
        })

        return best_model, val_mape, random_search.best_params_

    def select_best_model(self):
        """Select the best model based on validation MAPE"""
        logger.info("Selecting best model...")

        best_result = min(self.training_history, key=lambda x: x['val_mape'])
        self.best_model_name = best_result['model']
        self.best_params = best_result['params']

        logger.info(f"Best model: {self.best_model_name} with MAPE: {best_result['val_mape']:.4f}%")

        return best_result

    def get_feature_importance(self, feature_names, top_n=20):
        """Get feature importance from the best model"""
        if self.best_model is None:
            return None

        try:
            if hasattr(self.best_model, 'feature_importances_'):
                importances = self.best_model.feature_importances_
                feature_importance = pd.DataFrame({
                    'feature': feature_names,
                    'importance': importances
                }).sort_values('importance', ascending=False).head(top_n)

                return feature_importance
        except Exception as e:
            logger.error(f"Error getting feature importance: {e}")

        return None

    def save_model(self, model, model_name):
        """Save trained model to disk"""
        model_path = config.MODELS_DIR / f"{model_name}.pkl"
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")

    def run(self, train_set, val_set, feature_columns):
        """Run the complete model training pipeline"""
        logger.info("Starting Model Training Agent...")

        # Prepare data
        X_train = train_set[feature_columns]
        y_train = train_set[config.TARGET_COLUMN]
        X_val = val_set[feature_columns]
        y_val = val_set[config.TARGET_COLUMN]

        logger.info(f"Training set size: {len(X_train)}")
        logger.info(f"Validation set size: {len(X_val)}")
        logger.info(f"Number of features: {len(feature_columns)}")

        # Train multiple models
        xgb_model, xgb_mape, xgb_params = self.train_xgboost(X_train, y_train, X_val, y_val)
        self.models['XGBoost'] = xgb_model

        lgb_model, lgb_mape, lgb_params = self.train_lightgbm(X_train, y_train, X_val, y_val)
        self.models['LightGBM'] = lgb_model

        rf_model, rf_mape, rf_params = self.train_random_forest(X_train, y_train, X_val, y_val)
        self.models['RandomForest'] = rf_model

        # Select best model
        best_result = self.select_best_model()
        self.best_model = self.models[self.best_model_name]

        # Get feature importance
        feature_importance = self.get_feature_importance(feature_columns)

        # Save best model
        self.save_model(self.best_model, 'best_model')

        # Save all models
        for name, model in self.models.items():
            self.save_model(model, name.lower())

        logger.info("Model training completed successfully")

        return {
            'best_model': self.best_model,
            'best_model_name': self.best_model_name,
            'best_params': self.best_params,
            'training_history': self.training_history,
            'feature_importance': feature_importance,
            'models': self.models
        }
