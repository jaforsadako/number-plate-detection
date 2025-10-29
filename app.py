import cv2
import pytesseract
from flask import Flask, request, render_template, send_file
import os
from ultralytics import YOLO  # Import YOLO from the ultralytics package

# Initialize Flask app
app = Flask(__name__)

# Load the YOLOv8 model
model = YOLO("yolov8n.pt")  # Load the pre-trained YOLO model (ensure the correct model is downloaded)

# Set the path to Tesseract executable (update this if necessary)
# Make sure to specify the correct path to Tesseract executable
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'  # Add tesseract.exe at the end

# Function to detect license plates using YOLO and extract text using Tesseract OCR
def detect_license_plate(image_path):
    # Perform inference to detect license plates using YOLOv8
    results = model(image_path)  # Predict method returns the results (inference)

    # Access the first result (assuming a list of detections)
    result = results[0]

    # Extract Detected License Plates' Bounding Boxes
    boxes = result.boxes

    # Read the image for further processing
    image = cv2.imread(image_path)

    # Iterate over the detected license plates and perform OCR on each cropped license plate
    text_results = []
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]  # Get coordinates of the bounding box
        cropped_image = image[int(y1):int(y2), int(x1):int(x2)]  # Crop the detected license plate area

        # Convert the cropped image to grayscale for better OCR performance
        gray_cropped = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2GRAY)

        # Apply thresholding for better text recognition (optional)
        _, thresh_cropped = cv2.threshold(gray_cropped, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Use pytesseract to extract text (license plate number) from the cropped image
        text = pytesseract.image_to_string(thresh_cropped, config="--psm 8")  # psm 8 is for single word/line
        text_results.append(text.strip())  # Collect the detected text

        # Optionally, draw the bounding box on the original image
        color = (0, 255, 0)  # Green color for bounding box
        image = cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

    # Save the output image with bounding boxes drawn
    output_image_path = "static/predicted_license_plate.jpg"
    cv2.imwrite(output_image_path, image)

    return text_results, output_image_path

# Flask route to handle image upload and processing
@app.route("/", methods=["GET", "POST"])
def upload_image():
    if request.method == "POST":
        # Get the uploaded file
        file = request.files["file"]
        
        # Save the uploaded image to the 'static' folder
        input_image_path = os.path.join("static", file.filename)
        file.save(input_image_path)
        
        # Process the image and detect license plates
        detected_text, output_image_path = detect_license_plate(input_image_path)

        # Return the result (detected text and image with bounding boxes)
        return render_template("index.html", detected_text=detected_text, output_image_path=output_image_path)

    return render_template("index.html")

# Run the Flask app
if __name__ == "__main__":
    app.run(debug=True)
