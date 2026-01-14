# Edge-Cloud Face Recognition with AWS IoT Greengrass

A hybrid edge-cloud face recognition system that performs face detection at the edge using AWS IoT Greengrass and face recognition in the cloud using AWS Lambda. This architecture minimizes latency and bandwidth usage by processing images locally on IoT devices before sending only detected faces to the cloud.

## Architecture Overview

```
+-------------+     +------------------+     +-----------+     +------------------+     +-----------+
|   Client    | --> |  IoT Greengrass  | --> | SQS Queue | --> | Face Recognition | --> | SQS Queue |
| (Publisher) |     |  Face Detection  |     | (Request) |     | Lambda (Cloud)   |     | (Response)|
+-------------+     |  (Edge Device)   |     +-----------+     +------------------+     +-----------+
      |             +------------------+
      |                    ^
      v                    |
+-------------+     +------+------+
| MQTT Broker | --> | IoT Thing   |
| (AWS IoT)   |     | Subscriber  |
+-------------+     +-------------+
```

## Components

### Face Detection (Edge - Greengrass Component)

A Greengrass component running on the edge device that performs face detection locally.

**Technology:** MTCNN from facenet-pytorch running on CPU

**Responsibilities:**
- Subscribe to MQTT topic for incoming image data
- Detect faces using MTCNN model
- Crop and encode detected face regions
- Send detected faces to SQS request queue
- Handle no-face cases by sending directly to response queue

**MQTT Communication:**
- Subscribes to: `clients/<device-id>-IoTThing`
- Uses mutual TLS (mTLS) for secure communication
- Maintains persistent MQTT connection

**Message Format (Input):**
```json
{
  "image": "<base64-encoded-image>",
  "request_id": "<unique-identifier>",
  "filename": "<original-filename>"
}
```

### Face Recognition (Cloud - Lambda)

AWS Lambda function that processes detected faces sent from the edge.

**Technology:** InceptionResnetV1 (FaceNet) pretrained on VGGFace2

**Responsibilities:**
- Triggered by SQS messages containing detected faces
- Generate face embeddings using FaceNet
- Match against pre-computed embedding database
- Return recognition results to response queue

## AWS Services Used

| Service | Purpose |
|---------|---------|
| IoT Greengrass | Manages edge device and component deployment |
| IoT Core | MQTT message broker for edge communication |
| Lambda | Cloud-based face recognition processing |
| SQS | Message queuing between edge and cloud |

## Edge Device Setup

### Greengrass Core Requirements

- Linux-based device (Raspberry Pi, EC2, etc.)
- Greengrass V2 runtime installed
- Python 3.x with PyTorch support
- SSL certificates for IoT authentication

### Certificate Configuration

The edge component requires the following certificates in `/greengrass/v2`:
- `thingCert.crt` - Device certificate
- `privKey.key` - Private key
- `rootCA.pem` - AWS Root CA certificate

## Technical Details

**Face Detection (Edge):**
- MTCNN with image size 240x240
- CPU inference optimized
- Margin: 0, Min face size: 20 pixels

**Face Recognition (Cloud):**
- InceptionResnetV1 pretrained on VGGFace2
- Pre-loaded embeddings for faster inference
- Euclidean distance matching

**Communication:**
- MQTT QoS: AT_LEAST_ONCE
- Keep-alive: 30 seconds
- Clean session: False (persistent subscriptions)

## Prerequisites

- AWS Account with IoT, Greengrass, Lambda, and SQS permissions
- Edge device with Greengrass V2 installed
- IoT Thing registered in AWS IoT Core
- Pre-computed face embeddings file

## Dependencies

### Edge Component
```
torch
facenet-pytorch
numpy
Pillow
boto3
awsiotsdk
awscrt
```

### Cloud Lambda
```
torch
facenet-pytorch
numpy
Pillow
boto3
```

## Deployment

### Edge Deployment

1. Register IoT Thing in AWS IoT Core
2. Generate and download device certificates
3. Install Greengrass V2 on edge device
4. Create Greengrass component with face detection code
5. Deploy component to Greengrass core device

### Cloud Deployment

1. Create Lambda function with face recognition code
2. Include pre-computed embeddings in deployment package
3. Create SQS queues (request and response)
4. Configure SQS trigger for Lambda

## Usage

Publish image to MQTT topic:

```python
import json
import base64

# Read and encode image
with open("face.jpg", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

# Publish to MQTT
message = {
    "image": image_b64,
    "request_id": "req-001",
    "filename": "face.jpg"
}

mqtt_client.publish(
    topic="clients/<device-id>-IoTThing",
    payload=json.dumps(message)
)
```

## Benefits of Edge-Cloud Architecture

- **Reduced Latency:** Face detection happens locally, reducing round-trip time
- **Bandwidth Optimization:** Only cropped face images are sent to cloud
- **Offline Capability:** Edge detection works even with intermittent connectivity
- **Cost Efficiency:** Reduces Lambda invocations by filtering no-face images at edge
- **Privacy:** Raw images can be processed locally without leaving the premises

## Project Context

This project was developed as part of a Cloud Computing course at Arizona State University, demonstrating edge computing concepts using AWS IoT Greengrass, hybrid edge-cloud architectures, MQTT communication patterns, and deployment of machine learning models on resource-constrained devices.
