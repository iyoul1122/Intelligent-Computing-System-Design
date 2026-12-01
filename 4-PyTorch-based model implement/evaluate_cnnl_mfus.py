import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms

IMAGE_PATH = ''

# 网络结构模块
def vgg19():
    layers = [
        'conv1_1', 'relu1_1', 'conv1_2', 'relu1_2', 'pool1',
        'conv2_1', 'relu2_1', 'conv2_2', 'relu2_2', 'pool2',
        'conv3_1', 'relu3_1', 'conv3_2', 'relu3_2', 'conv3_3', 'relu3_3', 'conv3_4', 'relu3_4', 'pool3',
        'conv4_1', 'relu4_1', 'conv4_2', 'relu4_2', 'conv4_3', 'relu4_3', 'conv4_4', 'relu4_4', 'pool4',
        'conv5_1', 'relu5_1', 'conv5_2', 'relu5_2', 'conv5_3', 'relu5_3', 'conv5_4', 'relu5_4', 'pool5'
        'flatten', 'fc6', 'relu6', 'fc7', 'relu7', 'fc8', 'softmax'
    ]
    layer_container = nn.Sequential()
    in_channels = 3
    num_classes = 1000
    for i, layer_name in enumerate(layers):
        # 卷积层
        if layer_name.startswith('conv'):
            if layer_name.startswith('conv1'):
                out_channels = 64
            elif layer_name.startswith('conv2'):
                out_channels = 128
            elif layer_name.startswith('conv3'):
                out_channels = 256
            else:
                out_channels = 512
            conv_layer = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            layer_container.add_module(layer_name, conv_layer)
            in_channels = out_channels
        # RELU激活层
        elif layer_name.startswith('relu'):
            relu_layer = nn.ReLU(inplace=True)
            layer_container.add_module(layer_name, relu_layer)
        # 最大池化层
        elif layer_name.startswith('pool'):
            pool_layer = nn.MaxPool2d(kernel_size=2, stride=2)
            layer_container.add_module(layer_name, pool_layer)
        # flatten层
        elif layer_name == 'flatten':
            flatten_layer = nn.Flatten()
            layer_container.add_module(layer_name, flatten_layer)
        # 全连接层
        elif layer_name == 'fc6':
            fc_layer = nn.Linear(25088, 4096)
            layer_container.add_module(layer_name, fc_layer)
        elif layer_name == 'fc7':
            fc_layer = nn.Linear(4096, 4096)
            layer_container.add_module(layer_name, fc_layer)
        elif layer_name == 'fc8':
            fc_layer = nn.Linear(4096, num_classes)
            layer_container.add_module(layer_name, fc_layer)
        # softmax层
        elif layer_name == 'softmax':
            softmax_layer = nn.Softmax(dim=1)
            layer_container.add_module(layer_name, softmax_layer)

    return layer_container


# 数据加载模块
def load_image(path):
    image = Image.open(path).convert('RGB')
    transform = transforms.Compose([transforms.Resize(256),
                                    transforms.CenterCrop(224),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                         std=[0.229, 0.224, 0.225])])
    image = transform(image)
    # 对第 0维进行扩展
    image = image.unsqueeze(0)
    return image


# DLP推理模块
if __name__ == "__main__":
    input_image = load_image(IMAGE_PATH)
    # 加载模型
    net = vgg19()
    net.load_state_dict(torch.load('', map_location=torch.device('cpu')))
    # 模型进入推理模式
    net.eval()
    # 生成示例输入张量
    example_forward_input = torch.randn((1, 3, 224, 224), dtype=torch.float32)
    # 动态图转为静态图
    net_trace = torch.jit.trace(net, example_forward_input)
    # 将输入图像拷贝到 MLU设备
    input_image = input_image.to('mlu')
    # 将 net_trace拷贝到 MLU设备
    net_traced = net_trace.to('mlu')
    # 进行推理
    prob = net_traced(input_image)
    # 将 prob拷贝回 CPU
    prob = prob.to('cpu')
    with open('') as f:
        classes = [line.strip() for line in f.readlines()]
        _, indices = torch.sort(prob, descending=True)
    print("Classification result: id = %s, prob = %f" %
            (classes[indices[0][0]], prob[0][indices[0][0]].item()))
    if classes[indices[0][0]] == 'strawberry':
        print('TEST RESULTPASS.')
    else:
        print('TEST RESULT FAILED.')
        exit()