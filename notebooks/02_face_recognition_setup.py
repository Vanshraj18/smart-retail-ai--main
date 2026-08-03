# %% [markdown]
# # 02 - Face Recognition Setup (Module A3)
#
# Walks through: detecting faces with Haar cascades, enrolling customers,
# training an LBPH recognizer, and testing recognition on a held-out photo.
#
# ⚠️ Ethics note (include a version of this in your project report):
# Facial recognition on real people raises consent, privacy, and bias
# concerns. Only enroll people who have explicitly consented, avoid storing
# raw images longer than necessary (this demo only needs encodings/model
# weights, not the source photos), and be aware that face-recognition
# accuracy can vary across demographic groups -- evaluate accordingly before
# using this in any real deployment.

# %%
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import cv2  # noqa: E402
from app.utils import cv_utils  # noqa: E402
from scripts.train_all_models import train_face_recognizer, ensure_haar_cascade_copied  # noqa: E402

# %% [markdown]
# ## Step 1: Enroll customers
# Add photos to `data/sample_faces/<customer_id>/*.jpg` (see the README in
# that folder). Each subfolder name becomes the `customer_id` returned by the
# `/recognize-face` endpoint.

# %%
ensure_haar_cascade_copied()
train_face_recognizer()

# %% [markdown]
# ## Step 2: Quick manual test
# Point this at any photo (ideally one NOT used during enrollment) to see the
# detected face box and a visual sanity check before hitting the API.

# %%
def preview_face_detection(image_path: str):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Could not read {image_path}")
        return
    boxes = cv_utils.detect_faces(img)
    print(f"Detected {len(boxes)} face(s): {boxes}")
    annotated = cv_utils.draw_bounding_boxes(img, boxes)
    out_path = "notebooks/_face_preview.png"
    cv2.imwrite(out_path, annotated)
    print(f"Saved annotated preview -> {out_path}")


# Example:
# preview_face_detection("data/sample_faces/customer_001/photo1.jpg")
