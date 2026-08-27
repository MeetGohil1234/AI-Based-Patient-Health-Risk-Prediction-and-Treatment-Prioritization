import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

from fuzzy.fuzzy_rules import RULE_DESCRIPTIONS


def clinical_concern_score(patient: dict) -> float:
    glucose = np.clip((float(patient["blood_glucose_level"]) - 100) / 180, 0, 1)
    hba1c = np.clip((float(patient["HbA1c_level"]) - 5.0) / 4.0, 0, 1)
    bmi = np.clip((float(patient["bmi"]) - 18.5) / 25, 0, 1)
    comorbidity = (int(patient["hypertension"]) + int(patient["heart_disease"])) / 2
    return float(np.clip(100 * (0.45 * glucose + 0.30 * hba1c + 0.15 * bmi + 0.10 * comorbidity), 0, 100))


def comorbidity_score(patient: dict) -> float:
    bmi_factor = np.clip((float(patient["bmi"]) - 25) / 20, 0, 1)
    return float(np.clip(100 * (0.45 * int(patient["hypertension"]) + 0.35 * int(patient["heart_disease"]) + 0.20 * bmi_factor), 0, 100))


def _system():
    risk = ctrl.Antecedent(np.arange(0, 101, 1), "risk")
    concern = ctrl.Antecedent(np.arange(0, 101, 1), "concern")
    comorbidity = ctrl.Antecedent(np.arange(0, 101, 1), "comorbidity")
    priority = ctrl.Consequent(np.arange(0, 101, 1), "priority")
    for variable in [risk, concern, comorbidity]:
        variable["low"] = fuzz.trimf(variable.universe, [0, 0, 45])
        variable["medium"] = fuzz.trimf(variable.universe, [25, 50, 75])
        variable["high"] = fuzz.trimf(variable.universe, [55, 100, 100])
    priority["routine"] = fuzz.trimf(priority.universe, [0, 0, 30])
    priority["moderate"] = fuzz.trimf(priority.universe, [20, 45, 70])
    priority["high"] = fuzz.trimf(priority.universe, [55, 75, 90])
    priority["urgent"] = fuzz.trimf(priority.universe, [80, 100, 100])
    rules = [
        ctrl.Rule(risk["high"] & concern["high"], priority["urgent"]),
        ctrl.Rule(risk["high"] & concern["medium"], priority["high"]),
        ctrl.Rule(risk["high"] & concern["low"], priority["high"]),
        ctrl.Rule(risk["medium"] & concern["high"], priority["high"]),
        ctrl.Rule(risk["medium"] & concern["medium"], priority["moderate"]),
        ctrl.Rule(risk["medium"] & concern["low"], priority["moderate"]),
        ctrl.Rule(risk["low"] & concern["high"], priority["moderate"]),
        ctrl.Rule(risk["low"] & concern["medium"], priority["moderate"]),
        ctrl.Rule(risk["low"] & concern["low"], priority["routine"]),
        ctrl.Rule(risk["medium"] & comorbidity["high"], priority["high"]),
    ]
    return ctrl.ControlSystem(rules)


def assess_priority(patient: dict, risk_probability: float) -> dict:
    concern_score = clinical_concern_score(patient)
    comorbidity = comorbidity_score(patient)
    simulation = ctrl.ControlSystemSimulation(_system())
    simulation.input["risk"] = risk_probability * 100
    simulation.input["concern"] = concern_score
    simulation.input["comorbidity"] = comorbidity
    simulation.compute()
    fuzzy_score = float(np.clip(simulation.output["priority"], 0, 100))
    if fuzzy_score >= 80:
        category = "Urgent"
    elif fuzzy_score >= 55:
        category = "High"
    elif fuzzy_score >= 30:
        category = "Moderate"
    else:
        category = "Routine"
    return {"fuzzy_score": fuzzy_score, "priority_category": category, "clinical_concern_score": concern_score, "comorbidity_score": comorbidity, "rule_basis": RULE_DESCRIPTIONS}
