import math

def euclidean_distance(p1, p2):
    return math.sqrt(
        (p1[0] - p2[0]) ** 2 +
        (p1[1] - p2[1]) ** 2
    )

def calculate_ear(eye_points):
    A = euclidean_distance(eye_points[1], eye_points[5])
    B = euclidean_distance(eye_points[2], eye_points[4])
    C = euclidean_distance(eye_points[0], eye_points[3])

    return (A + B) / (2.0 * C)

def calculate_mar(mouth_points):
    vertical = euclidean_distance(
        mouth_points[0],
        mouth_points[1]
    )

    horizontal = euclidean_distance(
        mouth_points[2],
        mouth_points[3]
    )

    return vertical / horizontal