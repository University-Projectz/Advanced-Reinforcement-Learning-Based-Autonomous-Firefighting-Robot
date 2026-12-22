// Checks the car's wiring one part at a time. Nothing moves until you send a key.
// Lift the wheels off the ground. Serial Monitor: 9600 baud.
//
//   f  should drive FORWARD    (if it goes backward: SWAP_FORWARD is wrong)
//   r  should turn RIGHT       (if it turns left:    SWAP_TURNS is wrong)
//   l  should turn LEFT
//   1  only the motors on channel A (pins 10, 9, 8)
//   2  only the motors on channel B (pins 5, 7, 6)
//   m  show the sensors for 10 seconds
//   c  check the sensor signal wires: with the pull-up on, a loose wire reads
//      about 1023 like the empty pin A3; a connected sensor stays lower
//   v  move the servo
//   p  run the pump for half a second (keep water away from the board)

#define enA 10
#define in1 9
#define in2 8
#define in3 7
#define in4 6
#define enB 5
#define ir_R A0
#define ir_F A1
#define ir_L A2
#define servo A4
#define pump A5

// Keep these the same as in rl_car.ino.
const bool SWAP_FORWARD = true;
const bool SWAP_TURNS = false;
const int SPEED = 160;

void motors(byte a, byte b, byte c, byte d) {
  digitalWrite(in1, a); digitalWrite(in2, b);
  digitalWrite(in3, c); digitalWrite(in4, d);
}

void run(const __FlashStringHelper *name, byte a, byte b, byte c, byte d) {
  Serial.println(name);
  motors(a, b, c, d);
  delay(700);
  motors(LOW, LOW, LOW, LOW);
}

void servoPulse(int angle) {
  digitalWrite(servo, HIGH);
  delayMicroseconds(angle * 11 + 500);
  digitalWrite(servo, LOW);
  delay(20);
}

void checkWire(const __FlashStringHelper *name, byte pin) {
  pinMode(pin, INPUT);
  delay(50); analogRead(pin);
  int normal = analogRead(pin);
  pinMode(pin, INPUT_PULLUP);
  delay(50); analogRead(pin);
  int pulled = analogRead(pin);
  pinMode(pin, INPUT);
  Serial.print(name);
  Serial.print(F("  normal ")); Serial.print(normal);
  Serial.print(F("  pull-up ")); Serial.println(pulled);
}

void setup() {
  Serial.begin(9600);
  int outputs[] = {enA, in1, in2, in3, in4, enB, servo, pump};
  for (byte i = 0; i < 8; i++) { pinMode(outputs[i], OUTPUT); digitalWrite(outputs[i], LOW); }
  analogWrite(enA, SPEED);
  analogWrite(enB, SPEED);
  Serial.println(F("Wiring test. Keys: f r l 1 2 m c v p"));
}

void loop() {
  if (!Serial.available()) return;
  char c = Serial.read();
  bool right = (c == 'r') != SWAP_TURNS;
  if (c == 'f') run(F("FORWARD?"), !SWAP_FORWARD, SWAP_FORWARD, SWAP_FORWARD, !SWAP_FORWARD);
  else if (c == 'r') run(F("RIGHT?"), !right, right, !right, right);
  else if (c == 'l') run(F("LEFT?"), !right, right, !right, right);
  else if (c == '1') run(F("channel A only"), HIGH, LOW, LOW, LOW);
  else if (c == '2') run(F("channel B only"), LOW, LOW, HIGH, LOW);
  else if (c == 'm') {
    for (byte i = 0; i < 33; i++) {
      Serial.print(F("L ")); Serial.print(analogRead(ir_L));
      Serial.print(F("  F ")); Serial.print(analogRead(ir_F));
      Serial.print(F("  R ")); Serial.println(analogRead(ir_R));
      delay(300);
    }
  }
  else if (c == 'c') {
    checkWire(F("Left  A2"), ir_L);
    checkWire(F("Front A1"), ir_F);
    checkWire(F("Right A0"), ir_R);
    checkWire(F("Empty A3"), A3);
  }
  else if (c == 'v') {
    Serial.println(F("servo"));
    for (int a = 90; a <= 140; a += 2) servoPulse(a);
    for (int a = 140; a >= 40; a -= 2) servoPulse(a);
    for (int a = 40; a <= 90; a += 2) servoPulse(a);
  }
  else if (c == 'p') {
    Serial.println(F("pump"));
    digitalWrite(pump, HIGH); delay(500); digitalWrite(pump, LOW);
  }
}
