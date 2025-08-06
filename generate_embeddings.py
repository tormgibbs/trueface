import os
import cv2 as cv
import numpy as np
from keras_facenet import FaceNet
from mtcnn import MTCNN

DATASET_DIR = 'faces_dataset'
OUTPUT_FILE = 'faces_embeddings_done_4classes.npz'

detector = MTCNN()
embedder = FaceNet()

all_embeddings = []
all_names = []

def extract_face(image_path):
	image = cv.imread(image_path)
	if image is None:
		print(f"[!] Failed to load image {image_path}")
		return None
	rgb_image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
		
	results = detector.detect_faces(rgb_image)
	if not results:
		print(f"[!] No face detected in {image_path}")
		return None
		
	x, y, w, h = results[0]['box']
	x, y = abs(x), abs(y)
	face = rgb_image[y:y+h, x:x+w]
	face = cv.resize(face, (200, 200))
	return face

def generate_embeddings():
	for person_name in os.listdir(DATASET_DIR):
		person_dir = os.path.join(DATASET_DIR, person_name)
		if not os.path.isdir(person_dir):
			continue

		for img_file in os.listdir(person_dir):
			img_path = os.path.join(person_dir, img_file)
			face = extract_face(img_path)

			if face is not None:
				face = face.astype('float32')
				face = np.expand_dims(face, axis=0)
				embedding = embedder.embeddings(face)[0]

				all_embeddings.append(embedding)
				all_names.append(person_name)
				print(f"[+] Processed {img_file} as {person_name}")

	all_embeddings_np = np.array(all_embeddings)
	all_names_np = np.array(all_names)

	np.savez(OUTPUT_FILE, all_embeddings_np, all_names_np)
	print(f"\n✅ Saved {len(all_names)} face embeddings to '{OUTPUT_FILE}'")

if __name__ == "__main__":
	generate_embeddings()
