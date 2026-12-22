#
# Copyright (c) 2022 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import cv2
import numpy as np
import requests
import argparse

parser = argparse.ArgumentParser(description='Client for age gender recognition')
parser.add_argument('--rest_address', required=False, default='127.0.0.1',  help='Specify url to REST API service. default:127.0.0.1')
parser.add_argument('--rest_port', required=False, default=9001, help='Specify port to REST API service. default: 9178')
parser.add_argument('--model_name', required=False, default='age_gender', help='Model name to request. default: age_gender')
parser.add_argument('--image_input_path', required=True, help='Input image path.')
parser.add_argument('--image_width', required=False, default=62, help='Pipeline input image width. default: 62')
parser.add_argument('--image_height', required=False, default=62, help='Pipeline input image height. default: 62')

args = vars(parser.parse_args())

def getJpeg(path):

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    # retrieved array has BGR format and 0-255 normalization
    img = cv2.resize(img, (args["image_height"], args["image_width"]))
    img = img.transpose(2,0,1).reshape(1, 3, args["image_height"], args["image_width"])
    print(path, img.shape, "; data range:",np.amin(img),":",np.amax(img))
    return img

my_image = getJpeg(args["image_input_path"])


base_url = f'http://{args["rest_address"]}:{args["rest_port"]}/v2/models/{args["model_name"]}'
metadata = requests.get(base_url, timeout=15)
metadata.raise_for_status()
input_metadata = metadata.json()['inputs'][0]
data_obj = {'inputs': [{'name': input_metadata['name'], 'shape': list(my_image.shape),
                        'datatype': input_metadata['datatype'], 'data': my_image.astype(np.float32).flatten().tolist()}]}

result = requests.post(f'{base_url}/infer', json=data_obj, timeout=15)
result.raise_for_status()
result_dict = result.json()
print({output['name']: output['data'] for output in result_dict['outputs']})
