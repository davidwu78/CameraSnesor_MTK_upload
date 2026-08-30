"""
TrackNet10 : find out the ball on frame on 2D Coordinate System
"""
from datetime import datetime
import logging
import os
import threading
import json

import cv2
import numpy as np
import torch
import paho.mqtt.client as mqtt
from LayerCamera.CameraSystemC.recorder_module import ImageBuffer
from LayerCamera.HPCameraWidget import HPCameraWidget

from LayerSensing.TrackNet.TrackNet10.TrackNet10 import TrackNet10

from LayerSensing.TrackNet.Tracknet1000 import ImageBufferDataset, ImageBufferPredictor_v2
from lib.common import insertById, loadConfig, loadNodeConfig, ROOTDIR
from lib.point import Point, removeOutliers
from lib.writer import CSVWriter

class TrackNet1000Mqtt(threading.Thread):
    def __init__(self, nodename, mqttc:mqtt.Client, data_handler,
                 camera_origin_width:int, camera_origin_height:int,
                 path: str, weights_filename: str,
                 imgbuf: ImageBuffer, save_csv=True):
        """
        初始化 TrackNet1000 MQTT 推論執行緒。
        """
        threading.Thread.__init__(self)

        self.camera_origin_width = camera_origin_width
        self.camera_origin_height = camera_origin_height

        self.nodename = nodename
        

        model_path = f"{ROOTDIR}/LayerSensing/TrackNet/Tracknet1000/weights/best_core1_relax_opt3.dla"

        self.isProcessing = False

        self.predictor = ImageBufferPredictor_v2.ImageBufferPredictor(
            weight=model_path,
            image_buffer=imgbuf,
            output_width=camera_origin_width,
            output_height=camera_origin_height,
            mqttc=mqttc,
            data_handler=data_handler,
            path=path,
            preprocess_mode = "gpu",
        )

    def run(self):
        try:
            logging.info(f"{datetime.now()} {self.nodename} start processing...")
            self.predictor.start()
        except Exception as e:
            logging.error(e)
        finally:
            self.isProcessing = False
        logging.info(f"{self.nodename} EOF reached.")
        logging.info("{} terminated.".format(self.nodename))