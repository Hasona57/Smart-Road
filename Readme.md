# Smart Road Eye: AI-Powered Traffic Management System

## Project Overview

**Smart Road Eye** is a traffic management system as I see a challenge that faces my country which is the conjestion and the bad traffic distribution and the bad traffic light function as sometimes you find the other road is very emepty and the second road is full but they must wait untill the traffic light count down that what make me want to made this project where it use AI vision through webcam and AI model to detect cars and count them and detect emergency if there is one also another system to reduce the fast car speeds was added which is the ACTibump and another system for citzen which is the push button and the servo and there is a lane for emergency which is closed and open only if there is an emergency.

## Systems
- Detection system using Raspberry Pi 4 8Ram and camera module V2, but why cheaper RP cannot be used, because real-time computer vision needs a fast CPU and more memory that boards like Pi Zero or Pi 3 cannot provide. These boards cannot handle high-resolution camera input, run a model, and perform database communication. The RP4 8GB version offers enough processing power and RAM to handle detection and run it smoothly, as it can make more frames without lag, giving high accuracy. As I said it need memory so when using the webcam the ram of the device is used making it easier to use large models leading to high accuracy but that is not real so we used a model that is low simulating that we have the PI as you wont put a laptop next to the camera it must be something that can go with the budget.
- The speed ACTibump where IRs measure speed, and if it exceeds the limit, it opens the ACTibump to reduce the car speed.
- The push button, which indicates to the system that there are people who want to pass, and an ultrasonic sensor was added to reduce accidents, meaning keeping children safe.
- The lighting system where the LDR detects if it is night or day, then if it is night, the ultrasonic detects if there are cars or not to light the bulbs when it is needed (there is a car at night)

## Components
- WebCAM (camera computer vision processing)
- ESP32-DevKitC-32D (ESP-32 Development Board) (The main controller board)
- Arduino board (For local part of the road)
- Traffic Light Module (3-Color LED Module) (the traffic light indication on the road)
- 3 x Servo Motor SG90 (Emergency Gate, Speed Bump, and Pedestrian Gate or citizen lane gate)
- 2 x IR Sensor Module (Speed Detection Sensor 1 and 2)
- LDR Module (Light Dependent Resistor) (detecting day or night)
- HC-SR04 Ultrasonic Sensor (detecting if there are cars at night)
- Push Button (Pedestrian Crossing System)
- 5V Relay Module (switch to control turning on and off the LEDs)
- I2C LCD Display 16x2 (screen to display output of the system)
- Jumper Wires (Male-to-Male), Breadboard (830 Points), and Jumper Wires (Male-to-Female) to perform connections
- 5V 3A Power Supply (External) (to power the project with sufficient supply)
- Resistor 220Ω 1/4W (for Street LEDs)
- White LED 5mm (Street Lights)

## Components images
<div style="display: flex; flex-wrap: wrap; gap: 10px;">
  <img src="https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSmsrLPwu0O2U8fGgXK7gI-uRS-f0YfPm6gtFPQ8PU_7lEaeLPh-ZlOf24&s=10" width="300" height="300">
  <img src="Images/ESP32-WROOM-Board.jpg" width="300" height="300">
  <img src="Images/trafficlightmodule.jpg" width="300" height="300">
  <img src="Images/Servo-Motor-SG90.jpg" width="300" height="300">
  <img src="Images/LED-White5mm.jpg" width="300" height="300">
  <img src="Images/LCD16x2-I2C.jpg" width="300" height="300">
  <img src="Images/IR-Infrared.jpg" width="300" height="300">
  <img src="Images/Ultrasonic-Sensor-HC-SR04.jpg" width="300" height="300">
  <img src="Images/ldr.jpg" width="300" height="300">
  <img src="Images/pushbutton.jpg" width="300" height="300">
</div>

## Construction
- Starting to make the project, we used a cardboard and drew on it the road and focused on one side of the road, then we colored the drawing and the result as shown in the following images
<div style="display: flex; flex-wrap: wrap; gap: 10px;">
  <img src="Images/painting.jpg" width="300" height="300">
</div>
- Secondly, we printed a 3D part as the stand that will carry the traffic light and the camera module, as shown in the 3D folder and in the images following
<div style="display: flex; flex-wrap: wrap; gap: 10px;">
  <img src="Images/3D1.png" width="300" height="300">
  <img src="Images/3D2.png" width="300" height="300">
  <img src="Images/3D3.png" width="300" height="300">
</div>
- Third, we start adding the component that we can afford to get and make the connection beneath the road, and add some cups to carry it up upon the floor, then test the wired component in each system on its own, then test two systems, then check if all the systems are working together.

## AI
- First of all, I used the YOLO model directly without any training or making a specific model for my project, and it was good with actual images from real life, but for toy cars in the prototype, it always says mostly toy car without differentiation between the emergency and normal cars.
- Second, I used Edge Impulse as I saw a video on YouTube, so I tried to train a model using it, and the good thing is that it extracted as a library, so it can work offline so low latency, but I found a very low accuracy as it used a weak model for training.
- Third and will be used as it will be the most accurate way with RP which is using YOLO to train a specific model for my data and upload it to work on the RP local host and connected to the camera real-time sending the data real-time to the firebase and it will give higher accuracy as the YOLO is a heavy and strong model that I tested by the ESP32 CAM and it was accurate but the latency it very high it may take 20 minutes to change sence so we changed our mind to using RP as the main AI detection unit as it use local server that is not on a laptop or another device so it use network no as the camera is connected direct so it work face with very low latency also because its high processing unit it give higher frames with higher accuracy with a very low latency.

## How it works
- The Raspberry Pi sends the result through a real-time Firebase database, then the ESP32 receives it and processes it to choose if action needs to be taken, whether to change the traffic light time or to open the emergency gate, and the ESP32 processes other systems (light, push button, and speed bump) now instead of the RP to be the one who send the data it is now a webcam connected to one of our devices with python code which have the trained vision model on it and send the results to the real-time Firebase database then continue with the other steps normally and because of the high voltage and tasks on one microcontoller instead we get another one and distributed the tasks between them.
- The app gets data from the Firebase to display real-time data

## The Solution
The First Stage is Continuous Block Monitoring (CBM) where the road is divided into a series of blocks. A block is a specific part of the road that we had scaled consecutively helping in dealing with the whole road flawlessly, as working with the whole road as a whole as a realistic decision. Realistically each block represents about 225 meter from the road, but we made a ratio between the road and the prototype which equals 100 : 1 respectively. Each block is equipped with 2 sensing units which are embedded in the road. These detectors measure both the movement and accumulation of vehicles over time to allow the system to build a real time profile of the density of traffic and the development of congestion over the length of the corridor. This layer is the basis for sensory information upon which all further decisions are made.

The Second Stage, the CCU or Centralized Control Unit, is the stage in which the system collects all the data regarding the traffic levels and some of the concerning parameters that need to be identified before taking an action. Here the system manifested in the micro controller receives the raw data transmitted by the sensors and begins to analyze it to make the decisions that are necessary in the process of resolving the problem. It tries to identify the early signs of congestion. For instance, when one block is much more saturated than other adjacent blocks, the system initiates procedures to sort the flow and make decisions. This stage plays a central role in the mechanism as it ensures a seamless transition to the subsequent stage collecting all the data needed to start the sorting action. This stage implements our smart sorting algorithm system. Firstly, after having the data collected about the number of objects in a certain area the system then calculated a ratio of the number of objects relative to the maximum occupation. After that the algorithm finds the combination of objects that gives equal ratios for the selected number of roads. This ensures that each road has equal ratios to have the least overall congestion.

The Third Stage, Automatic Traffic Operation or ATO stage, is where the mechanism reveals its full significance. Dynamic traffic signals are established at the side of each block, permitting - if necessary - the temporary discontinuation of new inflow into the overloaded street. At the same time, it opens other available corridors. This ensures that the mechanism succeeds in releasing the flow without causing harm to the drivers already on the road. In simple terms, when a stream of vehicles is highly concentrated in a specific lane, the algorithm automatically start to clear the way for this stream by preventing any interference between this lane and the other lanes using the smart traffic signals, the system will pave the way for the vehicles to pass through before the congestion get out of hand until the stream move out successfully without causing any congestion. After that we repeat the cycle to clear the next highest congested road, one after one we sort the roads until we eliminate congestion completely.

The same logic applies to emergency cases. Once the sensors detect the approach of an authorized emergency vehicle, the system starts to clear all the blocks along the anticipated course of the vehicle. It does so by limiting the quantities able to enter adjacent blocks, synchronizing the flow, and organizing the closing of the gates in preparation, until the emergency vehicle can pass through safely. This shows the power of the system’s ability to adapt to circumstances to accomplish its aims.

## Changing the Raspberry Pi to match the budget
- PI zero 2 W, it is cheap, but its RAM and processor won't work for detection, so we searched a lot until we found RP 3B+, which is not good for detection either, but it is better than the zero 2 W and won't exceed the budget. and here is images for the least price we found.
<div style="display: flex; flex-wrap: wrap; gap: 10px;">
  <img src="Images/cart1.png" width="300" height="300">
  <img src="Images/cart2.png" width="300" height="300">
</div>

## Changing the Raspberry Pi to a webcam to match the budget
- PI 3B+ is not cheap for us as students to afford, so we searched for another cheaper option and the webcam was the selected one as it is cheap and can be connected to the PC and work fine with high accuracy after a lot of testing it was better than using an ESP32-CAM as the ESP32-CAM could not process images and the resolution is too bad also it take a lot of time.

## Full assembly images till now
<div style="display: flex; flex-wrap: wrap; gap: 10px;">
  <img src="Images/Full.jpg" width="300" height="300">
  <img src="Images/Full2.jpg" width="300" height="300">
  <img src="Images/connections.jpg" width="300" height="300">
</div>

## coding
- Python for the AI model and the webcame
- C++ for the ESP32 code and Arduino code
- Dart for Flutter app code

## Links
- https://drive.google.com/drive/folders/1oXieUDFhaSvpWXGAfWP8MMazlWLh3bht?usp=drive_link (Folder for full assembly and 3D video render)
- https://drive.google.com/drive/folders/1KsriBLeugqPdMsl5KT9PRbp6rbyMKrla?usp=sharing (3D Blender file)
- https://wokwi.com/projects/453308781447889921 (Arduino code)
- https://wokwi.com/projects/453387951416239105 (ESP32 code)

## cost
- As shown in [BOM.csv](https://github.com/Hasona57/Smart-Road/blob/79e5c046aa0be40c0b9f62295015dc0e1bf572b4/BOM.csv) approxmate price is **2,185.5 EGP**.
