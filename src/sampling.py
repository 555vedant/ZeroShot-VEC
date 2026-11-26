def class_balanced_record_weights(records, emotion_frequency, power, max_weight):
    power = float(power)
    max_weight = float(max_weight)
    if power < 0:
        raise ValueError("Class-balance power must be non-negative.")
    if max_weight <= 0:
        raise ValueError("Maximum class weight must be positive.")
    if not records:
        return []

    emotions = {record["emotion"] for record in records}
    class_count = len(emotions)
    record_count = len(records)
    weights = []

    for record in records:
        emotion = record["emotion"]
        frequency = int(emotion_frequency.get(emotion, 0))
        if frequency <= 0:
            raise ValueError(f"Missing positive frequency for emotion {emotion!r}.")

        weight = (record_count / (class_count * frequency)) ** power
        weights.append(min(weight, max_weight))

    return weights
