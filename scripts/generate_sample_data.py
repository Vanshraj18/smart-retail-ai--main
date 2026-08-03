"""
Generates a small synthetic demo dataset so the whole platform is runnable
out-of-the-box, WITHOUT requiring you to download Kaggle/LFW datasets first.

Creates:
  data/products/<category>/*.png   (synthetic product images, 5 classes)
  data/reviews.csv                 (labeled review text: Positive/Negative/Neutral)
  data/intents.json                (~25 chatbot intents)
  data/sample_faces/README.md      (instructions to enroll REAL consenting faces)

IMPORTANT: For product images and reviews this is *synthetic demo data* meant
to prove the pipeline end-to-end. Replace data/products/ with a real dataset
(Fashion-MNIST / Kaggle "Retail Product Checkout Dataset") and data/reviews.csv
with a real one (Kaggle "Women's E-Commerce Clothing Reviews") for a real
capstone submission -- see notebooks/ for guidance on both upgrades.
"""
import csv
import json
import random
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

random.seed(42)
np.random.seed(42)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PRODUCTS_DIR = DATA_DIR / "products"

# ---------------------------------------------------------------------------
# 1. Synthetic product images (one dominant HSV color range + shape noise
#    per category, so a color-histogram classifier can learn to separate them)
# ---------------------------------------------------------------------------
CATEGORY_COLOR_RANGES = {
    "shoes": [(10, 80, 200), (25, 150, 255)],       # orange/tan tones
    "bags": [(0, 0, 30), (20, 60, 90)],             # dark brown/black tones
    "electronics": [(0, 0, 180), (180, 30, 230)],   # grey/silver tones
    "clothing": [(100, 100, 150), (130, 200, 255)], # blue tones
    "groceries": [(35, 80, 120), (65, 200, 220)],   # green tones
}
IMAGES_PER_CATEGORY = 60
IMG_SIZE = 128


def make_product_image(category: str, idx: int) -> np.ndarray:
    low, high = CATEGORY_COLOR_RANGES[category]
    hsv = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    for c in range(3):
        hsv[:, :, c] = np.random.randint(low[c], high[c] + 1, (IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # add a few random shapes for texture/noise so it's not a flat color block
    for _ in range(random.randint(3, 8)):
        pt1 = (random.randint(0, IMG_SIZE), random.randint(0, IMG_SIZE))
        pt2 = (random.randint(0, IMG_SIZE), random.randint(0, IMG_SIZE))
        color = tuple(int(x) for x in np.random.randint(0, 255, 3))
        thickness = random.choice([-1, 1, 2, 3])
        if random.random() < 0.5:
            cv2.rectangle(bgr, pt1, pt2, color, thickness)
        else:
            radius = random.randint(5, 30)
            cv2.circle(bgr, pt1, radius, color, thickness)

    noise = np.random.randint(0, 15, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    bgr = cv2.add(bgr, noise)
    return bgr


def generate_products():
    if cv2 is None:
        print("[skip] opencv not installed, skipping product image generation.")
        return
    for category in CATEGORY_COLOR_RANGES:
        out_dir = PRODUCTS_DIR / category
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(IMAGES_PER_CATEGORY):
            img = make_product_image(category, i)
            cv2.imwrite(str(out_dir / f"{category}_{i:03d}.png"), img)
    print(f"[ok] Generated {IMAGES_PER_CATEGORY} synthetic images each for: "
          f"{', '.join(CATEGORY_COLOR_RANGES)}")


# ---------------------------------------------------------------------------
# 2. Synthetic labeled reviews dataset
# ---------------------------------------------------------------------------
POSITIVE_TEMPLATES = [
    "Absolutely love this {item}, the quality is amazing and it arrived early.",
    "Great {item}! Fits perfectly and looks even better in person.",
    "This {item} exceeded my expectations, highly recommend to everyone.",
    "Excellent quality {item} for the price, will definitely buy again.",
    "Super comfortable {item}, fast shipping and great customer service.",
    "I am so happy with this {item}, it's exactly what I wanted.",
    "Five stars for this {item}! Perfect fit and beautiful design.",
    "The {item} is fantastic, well made and stylish too.",
    "Best {item} I've purchased online, very satisfied with my order.",
    "This {item} is a great value, durable and looks premium.",
]
NEGATIVE_TEMPLATES = [
    "This {item} was a huge disappointment, poor quality and cheaply made.",
    "Terrible {item}, arrived damaged and customer service was unhelpful.",
    "I hate this {item}, it broke after just two uses.",
    "Very disappointed with this {item}, does not match the pictures at all.",
    "The {item} is overpriced for such low quality materials.",
    "Waste of money, this {item} stopped working within a week.",
    "Awful experience, the {item} was late and the wrong size.",
    "This {item} feels flimsy and cheap, would not recommend.",
    "Extremely dissatisfied with this {item}, requesting a refund.",
    "The {item} arrived defective and support ignored my emails.",
]
NEUTRAL_TEMPLATES = [
    "The {item} is okay, nothing special but does the job.",
    "Average {item}, works as described but not particularly impressive.",
    "This {item} is fine for the price, though there's room for improvement.",
    "It's an acceptable {item}, delivery took a bit longer than expected.",
    "The {item} matches the description, quality is fair.",
    "Not bad, not great -- this {item} is just a standard product.",
    "The {item} does what it's supposed to, packaging could be better.",
    "A decent {item} overall, would consider buying similar items again.",
    "The {item} is functional but the design feels a little dated.",
    "Received the {item} on time, quality is as expected for the price point.",
]
ITEMS = ["dress", "shoes", "backpack", "headphones", "jacket", "watch", "blender",
         "sneakers", "handbag", "t-shirt", "laptop stand", "coffee maker"]


def generate_reviews():
    rows = []
    for templates, label in [
        (POSITIVE_TEMPLATES, "Positive"),
        (NEGATIVE_TEMPLATES, "Negative"),
        (NEUTRAL_TEMPLATES, "Neutral"),
    ]:
        for template in templates:
            for item in ITEMS:
                rows.append({"review": template.format(item=item), "sentiment": label})

    random.shuffle(rows)
    out_path = DATA_DIR / "reviews.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["review", "sentiment"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[ok] Generated {len(rows)} labeled reviews -> {out_path}")


# ---------------------------------------------------------------------------
# 3. Chatbot intents.json (custom, ~25 intents covering common retail FAQs)
# ---------------------------------------------------------------------------
INTENTS = [
    {"tag": "greeting", "patterns": ["hi", "hello", "hey", "good morning", "good afternoon", "is anyone there"],
     "responses": ["Hello! Welcome to our store's support chat. How can I help you today?",
                   "Hi there! What can I help you with?"]},
    {"tag": "goodbye", "patterns": ["bye", "goodbye", "see you later", "talk to you later", "that's all thanks"],
     "responses": ["Goodbye! Have a great day.", "Thanks for chatting, take care!"]},
    {"tag": "thanks", "patterns": ["thanks", "thank you", "that helped", "appreciate it"],
     "responses": ["You're welcome!", "Happy to help!"]},
    {"tag": "order_status", "patterns": ["where is my order", "order status", "track my order", "has my order shipped",
                                         "where's my package", "when will my order arrive", "check my order"],
     "responses": ["You can track your order status from the 'My Orders' section, or share your order ID and I'll look it up.",
                   "Your order status is available under My Account > Orders. Do you have your order number handy?"]},
    {"tag": "return_policy", "patterns": ["return policy", "how do i return an item", "can i return this", "refund policy",
                                          "i want to return", "return my order", "return this item", "get a refund",
                                          "how to return"],
     "responses": ["You can return most items within 30 days of delivery for a full refund, as long as they're unused and in original packaging.",
                   "Our return window is 30 days from delivery. Start a return from 'My Orders' and select the item."]},
    {"tag": "store_hours", "patterns": ["store hours", "what time do you open", "when do you close", "are you open now"],
     "responses": ["Our stores are open Monday-Saturday 9am-9pm, and Sunday 10am-6pm.",
                   "We're open daily! Weekdays 9am-9pm, Sundays 10am-6pm."]},
    {"tag": "shipping_info", "patterns": ["shipping cost", "how long does shipping take", "delivery time", "do you ship internationally"],
     "responses": ["Standard shipping takes 3-5 business days and is free on orders over $50.",
                   "We ship within 3-5 business days domestically; international shipping takes 7-14 days."]},
    {"tag": "cancel_order", "patterns": ["cancel my order", "i want to cancel", "cancel order"],
     "responses": ["Orders can be cancelled within 1 hour of placing them from the 'My Orders' page. Would you like help finding it?"]},
    {"tag": "payment_methods", "patterns": ["payment methods", "how can i pay", "do you accept paypal", "do you accept credit card"],
     "responses": ["We accept Visa, Mastercard, American Express, PayPal, and Apple Pay."]},
    {"tag": "discount_codes", "patterns": ["discount code", "promo code", "do you have any coupons", "is there a sale"],
     "responses": ["You can check our current promotions on the homepage banner, or sign up for our newsletter for exclusive codes."]},
    {"tag": "loyalty_program", "patterns": ["loyalty program", "rewards points", "membership benefits"],
     "responses": ["Our loyalty program gives you 1 point per $1 spent, redeemable for discounts. Sign up for free in your account settings."]},
    {"tag": "product_availability", "patterns": ["is this in stock", "product availability", "when will this be back in stock"],
     "responses": ["Please share the product name or SKU and I can check current stock for you."]},
    {"tag": "size_guide", "patterns": ["size guide", "what size should i order", "sizing chart"],
     "responses": ["You can find our size guide on each product page under 'Size & Fit', with measurements in both inches and cm."]},
    {"tag": "warranty", "patterns": ["warranty", "is this covered under warranty", "product warranty"],
     "responses": ["Most electronics come with a 1-year manufacturer warranty. Check the product page for specific warranty terms."]},
    {"tag": "gift_card", "patterns": ["gift card", "buy a gift card", "check gift card balance"],
     "responses": ["Gift cards are available in $25-$200 denominations and can be purchased on our Gift Cards page."]},
    {"tag": "technical_issue", "patterns": ["website not working", "app is crashing", "can't log in", "checkout error"],
     "responses": ["Sorry about that! Please try clearing your browser cache, or let us know the exact error message so we can escalate it."]},
    {"tag": "complaint", "patterns": ["i want to file a complaint", "this is unacceptable", "i'm very unhappy"],
     "responses": ["I'm sorry to hear that. Could you share more details so I can escalate this to our support team right away?"]},
    {"tag": "contact_human", "patterns": ["talk to a human", "speak to an agent", "connect me to support", "real person"],
     "responses": ["Of course, connecting you to a live agent now. Average wait time is under 5 minutes."]},
    {"tag": "feedback", "patterns": ["i want to give feedback", "leave a review", "suggestion for you"],
     "responses": ["We'd love to hear it! You can leave a review on the product page or share it with me directly."]},
    {"tag": "price_match", "patterns": ["price match", "found it cheaper elsewhere", "do you match prices"],
     "responses": ["Yes, we offer price matching within 7 days of purchase for identical items from major retailers."]},
    {"tag": "exchange_item", "patterns": ["exchange this item", "can i swap for a different size", "exchange policy"],
     "responses": ["Exchanges follow the same 30-day window as returns. Choose 'Exchange' instead of 'Refund' when starting the process."]},
    {"tag": "membership_signup", "patterns": ["how do i sign up", "create an account", "become a member"],
     "responses": ["You can create a free account by clicking 'Sign Up' at the top of our site -- it only takes a minute!"]},
    {"tag": "order_invoice", "patterns": ["i need an invoice", "send me a receipt", "download my invoice"],
     "responses": ["Invoices are available under My Orders > select the order > Download Invoice."]},
    {"tag": "product_recommendation", "patterns": ["what do you recommend", "suggest something for me", "best seller"],
     "responses": ["Happy to help! What category are you shopping for -- clothing, electronics, or something else?"]},
    {"tag": "fallback", "patterns": [],
     "responses": ["I'm not sure I understood that. Could you rephrase, or ask about order status, returns, store hours, shipping, or payments?"]},
]


def generate_intents():
    out_path = DATA_DIR / "intents.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"intents": INTENTS}, f, indent=2)
    print(f"[ok] Generated {len(INTENTS)} chatbot intents -> {out_path}")


# ---------------------------------------------------------------------------
# 4. Face enrollment instructions (cannot synthesize real faces responsibly)
# ---------------------------------------------------------------------------
FACE_README = """# Face Enrollment (Module A3)

Face recognition requires REAL photos of consenting individuals -- synthetic
images cannot be used since Haar-cascade face detection looks for genuine
facial structure. This also matters for the ethics discussion required in
your report (consent, data privacy, bias).

## How to enroll customers for the demo

1. For each demo "customer", create a folder here named with their customer ID:
   data/sample_faces/customer_001/
   data/sample_faces/customer_002/

2. Add 3-5 clear, front-facing JPG/PNG photos of that person into their folder.
   (You can use your own photo with consent, or a public, permissively-licensed
   demo set such as a small subset of Labeled Faces in the Wild (LFW) -- for
   practice only, as noted in the project brief.)

3. Run: python scripts/train_all_models.py
   This will detect faces in each photo, train an LBPH recognizer, and save
   models/face_recognizer.yml + models/face_labels.pkl.

4. Test via POST /recognize-face with a new photo of an enrolled person.

If no folders are present, the training script will skip face-recognizer
training and the /recognize-face endpoint will return a 503 until you enroll
at least one customer.
"""


def write_face_readme():
    out_dir = DATA_DIR / "sample_faces"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "README.md", "w", encoding="utf-8") as f:
        f.write(FACE_README)
    print(f"[ok] Wrote face enrollment instructions -> {out_dir / 'README.md'}")


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    generate_products()
    generate_reviews()
    generate_intents()
    write_face_readme()
    print("\nAll sample data generated. Next: python scripts/train_all_models.py")
