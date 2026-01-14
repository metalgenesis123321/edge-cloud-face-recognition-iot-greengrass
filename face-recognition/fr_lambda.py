import json
import boto3
import torch
import base64
import numpy as np
from facenet_pytorch import InceptionResnetV1
from PIL import Image
import io
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sqs = boto3.client('sqs')
resp = 'https://sqs.us-east-1.amazonaws.com/915043506097/1234175958-resp-queue'

resnet = InceptionResnetV1(pretrained='vggface2').eval()
try:
    saved_data = torch.load('resnetV1_video_weights.pt')
    embedding_list = saved_data[0]
    name_list = saved_data[1]
    logger.info("Successfully loaded weights for face recognition")
except Exception as e:
    logger.error(f"Failed to load weights: {str(e)}")
    raise

def lambda_handler(event, context):
    if 'Records' not in event or not event['Records']:
        logger.error("No SQS records found in event")
        return {
            'statusCode': 400,
            'body': json.dumps({'error': 'No SQS records found in event'})
        }

    try:
        message = json.loads(event['Records'][0]['body'])
        logger.info(f"Received message: {message}")
    except (json.JSONDecodeError, KeyError, IndexError) as e:
        logger.error(f"Failed to parse SQS message: {str(e)}")
        return {
            'statusCode': 400,
            'body': json.dumps({'error': f'Failed to parse SQS message: {str(e)}'})
        }

    required_fields = ['request_id', 'face']
    missing_fields = [field for field in required_fields if field not in message]
    if missing_fields:
        logger.error(f"Missing required fields: {missing_fields}")
        return {
            'statusCode': 400,
            'body': json.dumps({'error': f'Missing required fields: {missing_fields}'})
        }

    request_id = message['request_id']
    face_base64 = message['face']
    filename = message.get('filename', 'unknown')

    try:
        face_data = base64.b64decode(face_base64)
        face_pil = Image.open(io.BytesIO(face_data)).convert("RGB")
        logger.info(f"Successfully decoded face image for request_id: {request_id}")
    except Exception as e:
        logger.error(f"Failed to decode face image for request_id {request_id}: {str(e)}")
        return {
            'statusCode': 400,
            'body': json.dumps({'error': f'Failed to decode face image: {str(e)}'})
        }

    try:
        face_numpy = np.array(face_pil, dtype=np.float32) / 255.0
        face_numpy = np.transpose(face_numpy, (2, 0, 1))
        face_tensor = torch.tensor(face_numpy)
        logger.info(f"Successfully converted image to tensor for request_id: {request_id}")
    except Exception as e:
        logger.error(f"Failed to convert image to tensor for request_id {request_id}: {str(e)}")
        return {
            'statusCode': 400,
            'body': json.dumps({'error': f'Failed to convert image to tensor: {str(e)}'})
        }

    try:
        emb = resnet(face_tensor.unsqueeze(0)).detach()
        dist_list = [torch.dist(emb, emb_db).item() for emb_db in embedding_list]
        idx_min = dist_list.index(min(dist_list))
        result = name_list[idx_min]
        logger.info(f"Recognized face for request_id {request_id}: {result}")
    except Exception as e:
        logger.error(f"Failed to recognize face for request_id {request_id}: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': f'Failed to recognize face: {str(e)}'})
        }

    response = {
        'request_id': request_id,
        'result': result,
        'filename': filename
    }
    try:
        sqs.send_message(
            QueueUrl=resp,
            MessageBody=json.dumps(response)
        )
        logger.info(f"Sent recognition result to SQS for request_id: {request_id}")
    except Exception as e:
        logger.error(f"Failed to send to SQS for request_id {request_id}: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': f'Failed to send to SQS: {str(e)}'})
        }

    return {
        'statusCode': 200,
        'body': json.dumps({'message': 'Face recognized successfully'})
    }
