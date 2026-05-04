from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from scipy.stats import boxcox
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


CONTINUOUS_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
MODEL_ORDER = ["svm", "random_forest", "knn", "decision_tree"]
MODEL_LABELS = {
    "svm": "SVM",
    "random_forest": "Random Forest",
    "knn": "KNN",
    "decision_tree": "Decision Tree",
}
MODEL_FILES = {
    "svm": "svm_pipeline.pkl",
    "random_forest": "random_forest_model.pkl",
    "knn": "knn_pipeline.pkl",
    "decision_tree": "decision_tree_model.pkl",
}
ENCODED_FEATURE_ORDER = [
    "age",
    "sex",
    "trestbps",
    "chol",
    "fbs",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "cp_1",
    "cp_2",
    "cp_3",
    "restecg_1",
    "restecg_2",
    "thal_1",
    "thal_2",
    "thal_3",
]
OPTION_LABELS = {
    "sex": {0: "Male", 1: "Female"},
    "cp": {
        0: "Typical angina",
        1: "Atypical angina",
        2: "Non-anginal pain",
        3: "Asymptomatic",
    },
    "fbs": {0: "Below 120 mg/dl", 1: "Above 120 mg/dl"},
    "restecg": {
        0: "Normal",
        1: "ST-T wave abnormality",
        2: "Left ventricular hypertrophy",
    },
    "exang": {0: "No", 1: "Yes"},
    "slope": {0: "Upsloping", 1: "Flat", 2: "Downsloping"},
    "ca": {
        0: "0 vessels",
        1: "1 vessel",
        2: "2 vessels",
        3: "3 vessels",
        4: "4 vessels",
    },
    "thal": {
        0: "Normal",
        1: "Fixed defect",
        2: "Reversible defect",
        3: "Not described",
    },
}


@dataclass(frozen=True)
class FormField:
    name: str
    label: str
    kind: str
    description: str
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None
    options: dict[int, str] | None = None


FORM_FIELDS = [
    FormField("age", "Age", "number", "Patient age in years.", 29, 77, 1),
    FormField("sex", "Sex", "select", "Biological sex coding used by the dataset.", options=OPTION_LABELS["sex"]),
    FormField("cp", "Chest Pain Type", "select", "Key symptom pattern observed before testing.", options=OPTION_LABELS["cp"]),
    FormField("trestbps", "Resting Blood Pressure", "number", "Resting blood pressure in mm Hg.", 94, 200, 1),
    FormField("chol", "Cholesterol", "number", "Serum cholesterol in mg/dl.", 126, 564, 1),
    FormField("fbs", "Fasting Blood Sugar", "select", "Whether fasting blood sugar exceeds 120 mg/dl.", options=OPTION_LABELS["fbs"]),
    FormField("restecg", "Resting ECG", "select", "Electrocardiographic result at rest.", options=OPTION_LABELS["restecg"]),
    FormField("thalach", "Max Heart Rate", "number", "Maximum heart rate achieved during stress test.", 71, 202, 1),
    FormField("exang", "Exercise Angina", "select", "Exercise-induced angina indicator.", options=OPTION_LABELS["exang"]),
    FormField("oldpeak", "Oldpeak", "number", "ST depression induced by exercise relative to rest.", 0, 6.2, 0.1),
    FormField("slope", "ST Slope", "select", "Slope of the peak exercise ST segment.", options=OPTION_LABELS["slope"]),
    FormField("ca", "Major Vessels", "select", "Number of major vessels colored by fluoroscopy.", options=OPTION_LABELS["ca"]),
    FormField("thal", "Thal", "select", "Thalium stress test result.", options=OPTION_LABELS["thal"]),
]


class HeartDiseaseService:
    def __init__(self, project_root: Path, model_dir: str = "saved_models") -> None:
        self.project_root = project_root
        self.dataset_path = project_root / "heart.csv"
        self.models_path = project_root / model_dir
        self.dataset = pd.read_csv(self.dataset_path)
        self.lambdas = joblib.load(self.models_path / "boxcox_lambdas.pkl")
        self.models = {
            name: joblib.load(self.models_path / file_name)
            for name, file_name in MODEL_FILES.items()
        }
        self.model_metrics = self._build_model_metrics()
        self.best_model = max(self.model_metrics, key=lambda item: item["recall_1"])
        self.dashboard_snapshot = self._build_dashboard_snapshot()

    def get_form_fields(self) -> list[FormField]:
        return FORM_FIELDS

    def get_default_form_values(self) -> dict[str, Any]:
        medians = {
            "age": int(self.dataset["age"].median()),
            "trestbps": int(self.dataset["trestbps"].median()),
            "chol": int(self.dataset["chol"].median()),
            "thalach": int(self.dataset["thalach"].median()),
            "oldpeak": float(self.dataset["oldpeak"].median()),
        }
        defaults: dict[str, Any] = {
            "sex": 1,
            "cp": 1,
            "fbs": 0,
            "restecg": 1,
            "exang": 0,
            "slope": 1,
            "ca": 0,
            "thal": 2,
        }
        defaults.update(medians)
        return defaults

    def get_page_context(self) -> dict[str, Any]:
        return {
            "stats": self.dashboard_snapshot["stats"],
            "insights": self.dashboard_snapshot["insights"],
            "feature_spotlights": self.dashboard_snapshot["feature_spotlights"],
            "model_metrics": self.model_metrics,
            "best_model": self.best_model,
            "form_fields": self.get_form_fields(),
            "form_values": self.get_default_form_values(),
            "prediction": None,
            "field_legend": self.dashboard_snapshot["field_legend"],
        }

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        record = pd.DataFrame([payload])
        features = self._transform_features(record)
        model = self.models["svm"]
        proba_1 = float(model.predict_proba(features)[0][1])
        prediction = int(model.predict(features)[0])
        return {
            "prediction": prediction,
            "probability_positive": round(proba_1 * 100, 2),
            "probability_negative": round((1 - proba_1) * 100, 2),
            "label": "Heart disease likely" if prediction == 1 else "Heart disease less likely",
            "tone": "alert" if prediction == 1 else "calm",
            "model_name": self.best_model["name"],
            "model_recall": self.best_model["recall_1"],
            "highlights": self._build_patient_highlights(payload, proba_1),
        }

    def _transform_features(self, features: pd.DataFrame) -> pd.DataFrame:
        encoded = pd.DataFrame(index=features.index)
        encoded["age"] = features["age"].astype(float)
        encoded["sex"] = features["sex"].astype(int)
        encoded["trestbps"] = features["trestbps"].astype(float)
        encoded["chol"] = features["chol"].astype(float)
        encoded["fbs"] = features["fbs"].astype(int)
        encoded["thalach"] = features["thalach"].astype(float)
        encoded["exang"] = features["exang"].astype(int)
        encoded["oldpeak"] = features["oldpeak"].astype(float) + 0.001
        encoded["slope"] = features["slope"].astype(int)
        encoded["ca"] = features["ca"].astype(int)

        for category in [1, 2, 3]:
            encoded[f"cp_{category}"] = (features["cp"].astype(int) == category).astype(int)
        for category in [1, 2]:
            encoded[f"restecg_{category}"] = (features["restecg"].astype(int) == category).astype(int)
        for category in [1, 2, 3]:
            encoded[f"thal_{category}"] = (features["thal"].astype(int) == category).astype(int)

        for feature_name in CONTINUOUS_FEATURES:
            encoded[feature_name] = boxcox(encoded[feature_name], lmbda=float(self.lambdas[feature_name]))

        return encoded[ENCODED_FEATURE_ORDER]

    def _build_model_metrics(self) -> list[dict[str, Any]]:
        X = self.dataset.drop(columns=["target"])
        y = self.dataset["target"]
        X_train, X_test, _, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=0,
            stratify=y,
        )
        X_test_transformed = self._transform_features(X_test.reset_index(drop=True))
        y_test = y_test.reset_index(drop=True)

        metrics: list[dict[str, Any]] = []
        for model_name in MODEL_ORDER:
            model = self.models[model_name]
            y_pred = model.predict(X_test_transformed)
            report = classification_report(y_test, y_pred, output_dict=True)
            metrics.append(
                {
                    "key": model_name,
                    "name": MODEL_LABELS[model_name],
                    "accuracy": round(float(accuracy_score(y_test, y_pred)), 2),
                    "precision_1": round(float(report["1"]["precision"]), 2),
                    "recall_1": round(float(report["1"]["recall"]), 2),
                    "f1_1": round(float(report["1"]["f1-score"]), 2),
                }
            )
        return sorted(metrics, key=lambda item: item["recall_1"], reverse=True)

    def _build_dashboard_snapshot(self) -> dict[str, Any]:
        positive_rate = round(float(self.dataset["target"].mean() * 100), 1)
        stats = [
            {"label": "Patients", "value": str(len(self.dataset)), "caption": "Rows available for analysis"},
            {"label": "Positive Class", "value": f"{positive_rate}%", "caption": "Heart disease prevalence"},
            {"label": "Best Recall", "value": f"{self.best_model['recall_1']:.2f}", "caption": f"{self.best_model['name']} on class 1"},
            {"label": "Top Accuracy", "value": f"{max(self.model_metrics, key=lambda item: item['accuracy'])['accuracy']:.2f}", "caption": "Best overall test accuracy"},
        ]

        chest_pain_rates = (
            self.dataset.groupby("cp")["target"]
            .mean()
            .sort_values(ascending=False)
            .mul(100)
            .round(1)
            .to_dict()
        )
        thal_rates = (
            self.dataset.groupby("thal")["target"]
            .mean()
            .sort_values(ascending=False)
            .mul(100)
            .round(1)
            .to_dict()
        )
        sex_rates = self.dataset.groupby("sex")["target"].mean().mul(100).round(1).to_dict()
        exang_rates = self.dataset.groupby("exang")["target"].mean().mul(100).round(1).to_dict()

        insights = [
            {
                "title": "Chest pain is a major discriminator",
                "body": f"{OPTION_LABELS['cp'][max(chest_pain_rates, key=chest_pain_rates.get)]} shows the highest positive-class rate at {max(chest_pain_rates.values()):.1f}%.",
            },
            {
                "title": "SVM protects recall the most",
                "body": f"The saved SVM reaches recall {self.best_model['recall_1']:.2f} for class 1, making it the safest choice when false negatives are expensive.",
            },
            {
                "title": "Exercise angina shifts the signal",
                "body": f"Target rate changes from {exang_rates.get(0, 0):.1f}% without exercise angina to {exang_rates.get(1, 0):.1f}% with exercise angina.",
            },
            {
                "title": "Thal categories carry strong signal",
                "body": f"{OPTION_LABELS['thal'][max(thal_rates, key=thal_rates.get)]} produces the largest heart-disease share at {max(thal_rates.values()):.1f}%.",
            },
        ]

        feature_spotlights = [
            {
                "metric": "Age",
                "value": f"{self.dataset['age'].mean():.1f} yrs",
                "caption": "Average age across the cohort",
            },
            {
                "metric": "Blood Pressure",
                "value": f"{self.dataset['trestbps'].mean():.1f}",
                "caption": "Average resting blood pressure",
            },
            {
                "metric": "Cholesterol",
                "value": f"{self.dataset['chol'].mean():.1f}",
                "caption": "Average cholesterol level",
            },
            {
                "metric": "Sex Split",
                "value": f"{sex_rates.get(1, 0):.1f}% / {sex_rates.get(0, 0):.1f}%",
                "caption": "Positive-class rate for female vs male coding",
            },
        ]

        field_legend = [
            {"name": "cp", "description": "0 Typical angina, 1 Atypical angina, 2 Non-anginal pain, 3 Asymptomatic"},
            {"name": "restecg", "description": "0 Normal, 1 ST-T abnormality, 2 Left ventricular hypertrophy"},
            {"name": "slope", "description": "0 Upsloping, 1 Flat, 2 Downsloping"},
            {"name": "thal", "description": "0 Normal, 1 Fixed defect, 2 Reversible defect, 3 Not described"},
        ]
        return {
            "stats": stats,
            "insights": insights,
            "feature_spotlights": feature_spotlights,
            "field_legend": field_legend,
        }

    def _build_patient_highlights(self, payload: dict[str, Any], probability: float) -> list[str]:
        notes: list[str] = []
        if payload["oldpeak"] >= 1.0:
            notes.append("Oldpeak is elevated, which usually strengthens the stress-induced abnormality signal.")
        if payload["ca"] >= 1:
            notes.append("Fluoroscopy shows at least one major vessel, a feature family that carried strong target separation in the EDA.")
        if payload["thal"] == 2:
            notes.append("The thal category is reversible defect, one of the strongest risk-linked patterns in the dataset.")
        if payload["exang"] == 1:
            notes.append("Exercise-induced angina is present and should be reviewed with the rest of the clinical picture.")
        if payload["trestbps"] >= 140:
            notes.append("Resting blood pressure sits in a higher range than the dataset median.")
        if payload["chol"] >= 240:
            notes.append("Cholesterol is above the dataset median and may amplify the overall risk profile.")
        if payload["thalach"] < 140:
            notes.append("Maximum heart rate is below the dataset median, which can contribute additional signal.")
        if probability >= 0.8 and not notes:
            notes.append("The model sees a concentrated high-risk pattern even though no single rule dominates the case.")
        if probability < 0.5 and not notes:
            notes.append("The submitted pattern stays closer to lower-risk cases seen in the held-out evaluation split.")
        return notes[:4]

