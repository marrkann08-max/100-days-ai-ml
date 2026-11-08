"""Landmark index groups on the 468-point MediaPipe face mesh.

The indices come from MediaPipe's `FaceLandmarksConnections` (checked in
tests). "Left" and "right" are the subject's own left and right, which matches
ARKit blendshape naming (``eyeBlinkLeft`` closes the subject's left eye).
"""

# Lid contours, ordered from the outer corner to the inner corner so that
# UPPER[i] sits above LOWER[i].
RIGHT_EYE_UPPER = (33, 246, 161, 160, 159, 158, 157, 173, 133)
RIGHT_EYE_LOWER = (33, 7, 163, 144, 145, 153, 154, 155, 133)
LEFT_EYE_UPPER = (263, 466, 388, 387, 386, 385, 384, 398, 362)
LEFT_EYE_LOWER = (263, 249, 390, 373, 374, 380, 381, 382, 362)

RIGHT_BROW = (46, 53, 52, 65, 55, 70, 63, 105, 66, 107)
LEFT_BROW = (276, 283, 282, 295, 285, 300, 293, 334, 296, 336)
RIGHT_BROW_INNER = (55, 65, 107, 66)
LEFT_BROW_INNER = (285, 295, 336, 296)

# Lips, each contour ordered from the subject's right corner to the left corner.
OUTER_UPPER_LIP = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291)
OUTER_LOWER_LIP = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291)
INNER_UPPER_LIP = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308)
INNER_LOWER_LIP = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308)
MOUTH_RIGHT_CORNER = 61
MOUTH_LEFT_CORNER = 291

FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109)

FOREHEAD_TOP = 10
CHIN = 152
NOSE_TIP = 1
NOSE_BRIDGE = 168
RIGHT_CHEEK_EDGE = 234
LEFT_CHEEK_EDGE = 454

# Blendshapes the rig provides. Names follow ARKit / MediaPipe so a live face
# tracked by MediaPipe can drive the avatar without any remapping.
BLENDSHAPES = (
    "eyeBlinkLeft", "eyeBlinkRight",
    "jawOpen",
    "mouthSmileLeft", "mouthSmileRight",
    "mouthFrownLeft", "mouthFrownRight",
    "mouthPucker", "mouthFunnel",
    "browInnerUp", "browDownLeft", "browDownRight",
)
