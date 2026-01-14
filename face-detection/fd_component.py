import os
import json
import base64
import boto3
import numpy as np
import awsiot
import sys
from awsiot import mqtt_connection_builder
from awscrt import mqtt
from PIL import Image
from io import BytesIO
import torch
import time
from datetime import datetime

def log(level, message):
    timestamp = datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%S.%fZ')
    print(f"{timestamp} {level} {message}")

facenet_path = os.path.join(os.path.dirname(__file__), 'facenet_pytorch')
if os.path.exists(facenet_path):
    sys.path.append(facenet_path)
else:
    log("ERROR", "facenet_pytorch directory not found in artifacts")
    sys.exit(1)
from facenet_pytorch import MTCNN

class FaceDetection:
    def __init__(self):
        try:
            self.mtcnn = MTCNN(image_size=240, margin=0, min_face_size=20, device='cpu')
        except Exception as e:
            log("ERROR", f"Failed to initialize MTCNN: {str(e)}")
            sys.exit(1)

    def face_detection_func(self, img, request_id):
        try:
            img_np = np.array(img)
            boxes, _ = self.mtcnn.detect(img_np)
            if boxes is not None and len(boxes) > 0:
                box = boxes[0]
                img_pil = img.crop((box[0], box[1], box[2], box[3]))
                buffered = BytesIO()
                img_pil.save(buffered, format="JPEG")
                face_encoded = base64.b64encode(buffered.getvalue()).decode('utf-8')
                return face_encoded
            else:
                return None
        except Exception as e:
            return None

def main():
    log("INFO", f"AWS_ACCESS_KEY_ID={os.getenv('AWS_ACCESS_KEY_ID')}")
    log("INFO", f"AWS_SECRET_ACCESS_KEY={os.getenv('AWS_SECRET_ACCESS_KEY')}")
    log("INFO", f"AWS_REGION={os.getenv('AWS_REGION')}")

    mqtt_topic = "clients/1234175958-IoTThing"
    request_queue = "https://sqs.us-east-1.amazonaws.com/915043506097/1234175958-req-queue"
    response_queue = "https://sqs.us-east-1.amazonaws.com/915043506097/1234175958-resp-queue"

    try:
        sqs = boto3.client('sqs',
            region_name='us-east-1',
            aws_access_key_id='use-yours-please!',
            aws_secret_access_key='AZJax1B32FYauI/Zt7iciof0FzfieDgvfnNAc6CG'
        )
        sqs.list_queues()
        log("INFO", "SQS W")
    except Exception as e:
        log("ERROR", f"SQS L :{str(e)}")
        sys.exit(1)

    try:
        mqtt_endpoint = "a2ewl1x7kd68pk-ats.iot.us-east-1.amazonaws.com"
        cert_dir = "/greengrass/v2"
        mqtt_connection = mqtt_connection_builder.mtls_from_path(
            endpoint=mqtt_endpoint,
            cert_filepath=os.path.join(cert_dir, 'thingCert.crt'),
            pri_key_filepath=os.path.join(cert_dir, 'privKey.key'),
            ca_filepath=os.path.join(cert_dir, 'rootCA.pem'),
            client_id='FaceDetectionComponent',
            clean_session=False,
            keep_alive_secs=30
        )
        connect_future = mqtt_connection.connect()
        connect_future.result()
        log("INFO", "Connected to MQTT endpoint")
    except Exception as e:
        log("ERROR", f"Failed to connect to MQTT: {str(e)}")
        sys.exit(1)

    face_detector = FaceDetection()

    def on_message_received(topic, payload, dup, qos, retain, **kwargs):
        try:
            message = json.loads(payload.decode('utf-8'))
            image = message.get('image')
            request_id = message.get('request_id')
            filename = message.get('filename', 'unknown')
            if not all([image, request_id]):
                log("ERROR", f"Missing required fields in message: {message}")
                return

            img_data = base64.b64decode(image)
            img = Image.open(BytesIO(img_data)).convert('RGB')
            result = face_detector.face_detection_func(img, request_id)

            if result:
                try:
                    sqs.send_message(
                        QueueUrl=request_queue,
                        MessageBody=json.dumps({
                            'request_id': request_id,
                            'face': result,
                            'filename': filename
                        })
                    )
                    log("INFO", f"Sent face: {request_id}, filename: {filename}")
                except Exception as e:
                    log("ERROR", f"Failed to send {request_id}: {str(e)}")
            else:
                try:
                    sqs.send_message(
                        QueueUrl=response_queue,
                        MessageBody=json.dumps({
                            'request_id': request_id,
                            'result': 'No-Face',
                            'filename': filename
                        })
                    )
                    log("INFO", f"Sent No-Face: {request_id}, filename: {filename}")
                except Exception as e:
                    log("ERROR", f"Failed to send No-Face {request_id}: {str(e)}")
        except Exception as e:
            log("ERROR", f"Error processing message on topic {topic}: {str(e)}")

    try:
        subscribe_future, _ = mqtt_connection.subscribe(
            topic=mqtt_topic,
            qos=mqtt.QoS.AT_LEAST_ONCE,
            callback=on_message_received
        )
        subscribe_future.result()
        log("INFO", f"Subscribed to topic: {mqtt_topic}")
    except Exception as e:
        log("ERROR", f"Failed to subscribe to topic {mqtt_topic}: {str(e)}")
        mqtt_connection.disconnect()
        sys.exit(1)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        disconnect_future = mqtt_connection.disconnect()
        disconnect_future.result()

if __name__ == "__main__":
    main()
