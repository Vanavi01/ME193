// Campus navigator: this sketch is UNCHANGED from unoQ_step_counter (same 50 Hz IMU stream).
// The navigator only uses the "imu" notifications; physical buttons D2/D3 become Left/Right labels.

// Step counter - MCU side (STM32 on Arduino UNO Q)
// Reads an MPU-6050/6500 at 50 Hz and sends it to the Linux side over the Bridge.
// Step labels arrive two ways and are timestamped on the same MCU clock as the IMU:
//   - "key_step" from the web page (A/D keys or tap zones), forwarded by main.py
//   - optional physical buttons on D2 (left) / D3 (right)
//
// Wiring:
//   MPU-6050 VCC -> 3.3V, or 5V if the breakout has an onboard regulator (GY-521),
//                   or use the Qwiic connector and set IMU_WIRE to Wire1 below
//   GND -> GND, SDA -> SDA, SCL -> SCL, AD0 -> GND (I2C address 0x68)
//   Optional buttons: D2 -> button -> GND, D3 -> button -> GND (internal pull-ups)

#include <Arduino_RouterBridge.h>
#include <Wire.h>

// I2C bus for the IMU: Wire = header SDA/SCL pins, Wire1 = Qwiic connector
#define IMU_WIRE Wire

const uint8_t  MPU_ADDR         = 0x68;
const uint32_t SAMPLE_PERIOD_MS = 20;   // 50 Hz; must match FS in train.py
const uint32_t DEBOUNCE_MS      = 30;

// Status codes sent to Python
const int STATUS_OK        = 0;
const int STATUS_MPU_FAIL  = 1;
const int STATUS_READ_FAIL = 2;

struct Button {
  uint8_t  pin;
  int      foot;        // 0 = left, 1 = right
  bool     stable;      // debounced state (HIGH = released)
  bool     lastRead;
  uint32_t lastChange;  // time of most recent edge = press time
};

Button buttons[2] = {
  {2, 0, HIGH, HIGH, 0},
  {3, 1, HIGH, HIGH, 0},
};

uint32_t nextSample = 0;
bool mpuOk = false;

// Key presses forwarded from the web page via Python. The Bridge callback only
// timestamps and queues the press; loop() sends it, so we never notify from
// inside a Bridge callback.
const uint8_t KEYQ = 16;
volatile uint32_t keyTime[KEYQ];
volatile uint8_t  keyFoot[KEYQ];
volatile uint8_t  keyHead = 0, keyTail = 0;

void onKeyStep(int foot) {
  uint8_t next = (keyHead + 1) % KEYQ;
  if (next == keyTail || foot < 0 || foot > 1) return;  // queue full or bad value
  keyTime[keyHead] = millis();
  keyFoot[keyHead] = (uint8_t)foot;
  keyHead = next;
}

void drainKeySteps() {
  while (keyTail != keyHead) {
    Bridge.notify("step", (unsigned long)keyTime[keyTail], (int)keyFoot[keyTail]);
    keyTail = (keyTail + 1) % KEYQ;
  }
}

void mpuWrite(uint8_t reg, uint8_t val) {
  IMU_WIRE.beginTransmission(MPU_ADDR);
  IMU_WIRE.write(reg);
  IMU_WIRE.write(val);
  IMU_WIRE.endTransmission();
}

int mpuReadReg(uint8_t reg) {
  IMU_WIRE.beginTransmission(MPU_ADDR);
  IMU_WIRE.write(reg);
  if (IMU_WIRE.endTransmission(false) != 0) return -1;
  if (IMU_WIRE.requestFrom(MPU_ADDR, (uint8_t)1) != 1) return -1;
  return IMU_WIRE.read();
}

bool mpuInit() {
  mpuWrite(0x6B, 0x80);  // PWR_MGMT_1: device reset
  delay(100);
  mpuWrite(0x6B, 0x01);  // wake up, clock = PLL with gyro X reference
  delay(10);
  mpuWrite(0x1A, 0x03);  // CONFIG: digital low-pass ~44 Hz (anti-aliasing for 50 Hz)
  mpuWrite(0x1B, 0x08);  // GYRO_CONFIG: +/-500 dps  -> 65.5 LSB/dps
  mpuWrite(0x1C, 0x10);  // ACCEL_CONFIG: +/-8 g     -> 4096 LSB/g (heel strikes can exceed 4 g)
  int who = mpuReadReg(0x75);
  return who == 0x68 || who == 0x70 || who == 0x71 || who == 0x73;  // 6050 / 6500 / 9250 variants
}

// Reads accel xyz, temp, gyro xyz as raw int16. Returns false on I2C error.
bool mpuRead(int16_t *v) {
  IMU_WIRE.beginTransmission(MPU_ADDR);
  IMU_WIRE.write(0x3B);
  if (IMU_WIRE.endTransmission(false) != 0) return false;
  if (IMU_WIRE.requestFrom(MPU_ADDR, (uint8_t)14) != 14) return false;
  for (int i = 0; i < 7; i++) {
    uint8_t hi = IMU_WIRE.read();
    uint8_t lo = IMU_WIRE.read();
    v[i] = (int16_t)((hi << 8) | lo);
  }
  return true;
}

void pollButtons(uint32_t now) {
  for (auto &b : buttons) {
    bool r = digitalRead(b.pin);
    if (r != b.lastRead) {
      b.lastRead = r;
      b.lastChange = now;
    }
    if ((now - b.lastChange) >= DEBOUNCE_MS && r != b.stable) {
      b.stable = r;
      if (r == LOW) {
        // Report the time of the edge, not the time debouncing finished.
        Bridge.notify("step", (unsigned long)b.lastChange, b.foot);
      }
    }
  }
}

void setup() {
  pinMode(buttons[0].pin, INPUT_PULLUP);
  pinMode(buttons[1].pin, INPUT_PULLUP);

  Bridge.begin();
  Bridge.provide("key_step", onKeyStep);
  IMU_WIRE.begin();
  IMU_WIRE.setClock(400000);

  mpuOk = mpuInit();
  Bridge.notify("status", mpuOk ? STATUS_OK : STATUS_MPU_FAIL);
  nextSample = millis();
}

void loop() {
  uint32_t now = millis();
  pollButtons(now);
  drainKeySteps();

  if (!mpuOk) {
    // Retry init once a second so a loose wire doesn't kill the session.
    static uint32_t lastTry = 0;
    if (now - lastTry > 1000) {
      lastTry = now;
      mpuOk = mpuInit();
      Bridge.notify("status", mpuOk ? STATUS_OK : STATUS_MPU_FAIL);
      nextSample = now;
    }
    return;
  }

  if ((int32_t)(now - nextSample) >= 0) {
    nextSample += SAMPLE_PERIOD_MS;
    if ((int32_t)(now - nextSample) > 100) nextSample = now + SAMPLE_PERIOD_MS;  // fell far behind

    int16_t v[7];
    if (mpuRead(v)) {
      // t, ax, ay, az, gx, gy, gz  (v[3] is temperature, skipped)
      Bridge.notify("imu", (unsigned long)now,
                    (int)v[0], (int)v[1], (int)v[2],
                    (int)v[4], (int)v[5], (int)v[6]);
    } else {
      Bridge.notify("status", STATUS_READ_FAIL);
    }
  }
}
