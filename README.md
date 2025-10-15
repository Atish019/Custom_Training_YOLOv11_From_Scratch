# YOLOv11 Custom Object Detection - Training & AWS Deployment

A complete web application for real-time object detection using custom-trained YOLOv11 model. This project provides a user-friendly interface to upload images and get instant detection results with bounding boxes and confidence scores.

## Project Overview

This project demonstrates:
- **Custom YOLOv11 model training from scratch**
- **Fine-tuning on domain-specific datasets using Roboflow**
- **RESTful API for real-time inference**
- **Docker containerization for deployment**
- **AWS cloud deployment with multiple options**

## Project Structure

```
├── templates/
│   └── index.html                                    # Web interface for model inference
├── best.pt                                           # Trained YOLOv11 model weights
├── Dockerfile                                        # Container configuration
├── index.py                                          # Main Flask/FastAPI application
├── inference.py                                      # Model inference logic
├── requirements.txt                                  # Python dependencies
├── Custom_Training_YOLOv11_From_Scratch.ipynb       # Training notebook
└── README.md                                         # Project documentation
```

## Features

-  Custom YOLOv11 model training with transfer learning
-  Roboflow integration for dataset management
-  RESTful API for real-time inference
-  Web interface for image upload and detection
-  Docker containerization
-  AWS deployment ready (EC2, ECS, Lambda, SageMaker)
-  Comprehensive training visualizations and metrics
-  Production-ready scalable architecture

## Prerequisites

### For Training:
- Google Colab environment (recommended) or local setup with CUDA-enabled GPU
- Roboflow account and API key
- Python 3.8+

### For Deployment:
- Docker (for containerization)
- AWS Account (for cloud deployment)


### Web Interface

Access the web interface at: `http://localhost:8000`

Upload an image through the browser to get real-time detection results with annotated bounding boxes and labels.

### 3. AWS Lambda + API Gateway

For serverless deployment with Lambda container images (up to 10GB):
- Optimize model for smaller size
- Use Lambda container support
- Configure API Gateway for HTTP endpoints


## Security Best Practices

- **Network Security**: Use AWS Security Groups to restrict access
- **HTTPS**: Enable HTTPS using AWS Certificate Manager
- **Secrets Management**: Store API keys in AWS Secrets Manager
- **IAM Roles**: Use IAM roles for service-to-service permissions
- **Logging**: Enable CloudWatch logging for monitoring and debugging
- **VPC**: Deploy in private subnets with NAT gateway for outbound traffic

## Requirements

ultralytics
opencv-python
torch
torchvision
flask
pillow
numpy
supervision
roboflow
boto3

## License

This project uses the Ultralytics YOLOv11 framework under the AGPL-3.0 license.

## Resources

- **Ultralytics Documentation**: https://docs.ultralytics.com
- **AWS Machine Learning**: https://aws.amazon.com/machine-learning
- **Roboflow Universe**: https://universe.roboflow.com
- **YOLOv11 Paper**: [https://arxiv.org/pdf/2410.17725]

## Contact & Support

For questions or support:
- Open an issue in the repository
- Check the [Ultralytics documentation](https://docs.ultralytics.com)
- Visit [AWS support](https://support.aws.amazon.com)
