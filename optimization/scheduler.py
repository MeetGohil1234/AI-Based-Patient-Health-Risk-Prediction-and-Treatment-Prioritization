def prioritize_patients(patients: list[dict], available_slots: int) -> list[dict]:
    if available_slots < 0:
        raise ValueError("available_slots cannot be negative")
    ranked = sorted(patients, key=lambda patient: (-float(patient["priority_score"]), str(patient["patient_identifier"])))
    for index, patient in enumerate(ranked):
        patient["rank"] = index + 1
        patient["assigned_slot"] = index + 1 if index < available_slots else None
        patient["status"] = "Assigned" if index < available_slots else "Waitlist"
    return ranked
