// Flame-following car that learns on the robot itself with tabular Q-learning.
// Board: Arduino UNO. Same wiring as the original Fire Fighter robot.
// Run wiring_test.ino first and copy its two SWAP answers below.
// The pump stays off and the servo is not used.
//
// Serial Monitor commands (9600 baud):
//   m  show raw sensor readings (motors off) - use it to check the thresholds
//   t  train (explore + learn)
//   r  run what was learned (no exploring, no learning)
//   x  stop the motors
//   q  print the Q-table
//   h  print the training history as CSV (for the report graph)
//   p  load the table trained in the simulation (then use r, or t to improve it)
//   c  clear everything and start learning from zero
//
// With no USB cable the car starts by itself 5 seconds after power on:
// it keeps training until epsilon reaches its minimum, then it just runs.

#include <EEPROM.h>
#include "pretrained.h"

// ---------- Pins ----------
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

// ---------- Wiring (check with wiring_test.ino) ----------
// The last sketch used on this car (Test_1.ino) had forward and backward
// swapped compared with the original project, so SWAP_FORWARD starts as true.
const bool SWAP_FORWARD = true;
const bool SWAP_TURNS = false;

// ---------- Tune these on the real car ----------
const int SPEED = 160;         // motor PWM, 0-255
const int SIDE_NEAR = 250;     // lower reading = stronger flame
const int SIDE_FAR = 650;       // this car reads about 740-830 with no flame
const int FRONT_NEAR = 350;
const int FRONT_FAR = 650;
const int FORWARD_MS = 200;    // how long one "forward" step lasts
const int TURN_MS = 150;       // how long one "turn" step lasts
const int SETTLE_MS = 100;     // wait for the car to stop before reading
const int MIN_CHANGE = 25;         // smaller sensor changes count as noise

// ---------- Q-learning ----------
const byte SEARCH_PHASES = 4;       // no flame: the search is split in 4 phases ...
const byte SEARCH_PHASE_STEPS = 6;  // ... of 6 steps (same as Simulation/config.py)
const byte N_STATES = 26 + SEARCH_PHASES;  // 26 "flame seen" states + 4 search phases = 30
const byte N_ACTIONS = 4;
const byte FORWARD = 0, RIGHT = 1, LEFT = 2, STOP = 3;
const float ALPHA = 0.2;       // learning rate
const float GAMMA = 0.9;       // discount factor
const float EPS_START = 0.9;
const float EPS_PRETRAINED = 0.3;
const float EPS_MIN = 0.05;
const float EPS_DECAY = 0.998; // per step

float Q[N_STATES][N_ACTIONS];
float epsilon = EPS_START;
int sR, sF, sL;                // latest sensor readings
char mode = 't';
byte lostSteps = 0;            // steps since a sensor last saw the flame (counts round the search phases)

// ---------- Saved data (EEPROM, 1024 bytes) ----------
const byte MAGIC = 0x53;                      // changed with the 30-state table: an old 28-state table is cleared
const int ADDR_EPS = 4;
const int ADDR_Q = 8;                         // 480 bytes
const int ADDR_COUNT = ADDR_Q + sizeof(Q);
const int ADDR_HISTORY = ADDR_COUNT + 2;
const int MAX_HISTORY = (1024 - ADDR_HISTORY) / 2;
const int BLOCK = 25;                         // steps per history point
int historyCount = 0;
int blockSteps = 0;
long blockReward = 0;

// ---------- Motors ----------
void motors(byte a, byte b, byte c, byte d) {
  digitalWrite(in1, a);
  digitalWrite(in2, b);
  digitalWrite(in3, c);
  digitalWrite(in4, d);
}
void stopCar()   { motors(LOW, LOW, LOW, LOW); }
void drive(bool swapped) { if (swapped) motors(LOW, HIGH, HIGH, LOW); else motors(HIGH, LOW, LOW, HIGH); }
void spin(bool swapped)  { if (swapped) motors(HIGH, LOW, HIGH, LOW); else motors(LOW, HIGH, LOW, HIGH); }
void forward()   { drive(SWAP_FORWARD); }
void turnRight() { spin(SWAP_TURNS); }
void turnLeft()  { spin(!SWAP_TURNS); }

// ---------- Sensors and state ----------
int readAverage(int pin) {
  long sum = 0;
  for (byte i = 0; i < 8; i++) sum += analogRead(pin);
  return sum / 8;
}

void readSensors() {
  sR = readAverage(ir_R);
  sF = readAverage(ir_F);
  sL = readAverage(ir_L);
}

// 0 = near, 1 = far, 2 = no flame
byte level(int value, int nearLimit, int farLimit) {
  if (value < nearLimit) return 0;
  if (value <= farLimit) return 1;
  return 2;
}

// 0-25: some sensor sees the flame. 26: no sensor sees it.
byte flameState() {
  return level(sL, SIDE_NEAR, SIDE_FAR) * 9
       + level(sF, FRONT_NEAR, FRONT_FAR) * 3
       + level(sR, SIDE_NEAR, SIDE_FAR);
}

// States 0-25: some sensor sees the flame.
// No flame: 26-29, the search phase. The phase changes every SEARCH_PHASE_STEPS steps,
// so the car can learn a search, for example: turn for a while, then drive somewhere else.
byte getState() {
  byte s = flameState();
  if (s < 26) return s;
  return 26 + lostSteps / SEARCH_PHASE_STEPS;
}

// Call once after every action, with fresh readings.
void countLostSteps() {
  if (flameState() < 26) lostSteps = 0;
  else lostSteps = (lostSteps + 1) % (SEARCH_PHASES * SEARCH_PHASE_STEPS);
}

bool atGoal() { return sF < FRONT_NEAR; }

// Higher = the flame is closer and more in front of the car.
int flameScore() {
  int side = sL < sR ? sL : sR;
  return (1023 - sF) + (1023 - side) / 4;
}

// ---------- Q-learning steps ----------
byte bestAction(byte s) {
  byte best = 0;
  for (byte a = 1; a < N_ACTIONS; a++)
    if (Q[s][a] > Q[s][best]) best = a;
  return best;
}

byte chooseAction(byte s, bool explore) {
  if (explore && random(1000) < (long)(epsilon * 1000)) return random(N_ACTIONS);
  return bestAction(s);
}

void doAction(byte a) {
  // Safety: never drive into a flame that is already close.
  if (a == FORWARD && !atGoal()) { forward(); delay(FORWARD_MS); }
  else if (a == RIGHT)           { turnRight(); delay(TURN_MS); }
  else if (a == LEFT)            { turnLeft(); delay(TURN_MS); }
  else                           { stopCar(); delay(TURN_MS); }
  stopCar();
  delay(SETTLE_MS);
}

int getReward(byte action, bool wasAtGoal, int scoreBefore) {
  if (wasAtGoal) return (action == STOP) ? 50 : -20;  // arrived: stay there
  if (atGoal()) return 50;                            // just arrived
  if (action == STOP) return -5;                      // waiting does not help
  int change = flameScore() - scoreBefore;
  if (change > MIN_CHANGE) return 10;
  if (change < -MIN_CHANGE) return -10;
  return -1;
}

void learn(byte s, byte a, int reward, byte next) {
  float target = reward + GAMMA * Q[next][bestAction(next)];
  Q[s][a] += ALPHA * (target - Q[s][a]);
}

// ---------- Save / load ----------
void save() {
  EEPROM.put(ADDR_EPS, epsilon);
  EEPROM.put(ADDR_Q, Q);
  EEPROM.put(ADDR_COUNT, historyCount);
  EEPROM.update(0, MAGIC);
}

void clearAll() {
  for (byte s = 0; s < N_STATES; s++)
    for (byte a = 0; a < N_ACTIONS; a++) Q[s][a] = 0;
  epsilon = EPS_START;
  historyCount = 0;
  blockSteps = 0;
  blockReward = 0;
  save();
}

void loadPretrained() {
  clearAll();
  for (byte s = 0; s < N_STATES; s++)
    for (byte a = 0; a < N_ACTIONS; a++)
      Q[s][a] = (int)pgm_read_word(&PRETRAINED[s][a]) / 10.0;
  epsilon = EPS_PRETRAINED;
  save();
}

void load() {
  if (EEPROM.read(0) != MAGIC) { clearAll(); return; }
  EEPROM.get(ADDR_EPS, epsilon);
  EEPROM.get(ADDR_Q, Q);
  EEPROM.get(ADDR_COUNT, historyCount);
}

void record(int reward) {
  blockReward += reward;
  if (++blockSteps < BLOCK) return;
  int average10 = blockReward * 10 / BLOCK;   // average reward x 10
  if (historyCount < MAX_HISTORY) {
    EEPROM.put(ADDR_HISTORY + historyCount * 2, average10);
    historyCount++;
  }
  save();
  Serial.print(F("avg reward "));
  Serial.print(average10 / 10.0);
  Serial.print(F("  epsilon "));
  Serial.println(epsilon);
  blockSteps = 0;
  blockReward = 0;
}

// ---------- Printing ----------
void printTable() {
  Serial.println(F("L F R (0=near 1=far 2=none) | forward right left stop"));
  for (byte s = 0; s < N_STATES; s++) {
    byte v = s < 26 ? s : 26;
    Serial.print(v / 9); Serial.print(' ');
    Serial.print(v / 3 % 3); Serial.print(' ');
    Serial.print(v % 3);
    if (s >= 26) { Serial.print(F(" (search phase ")); Serial.print(s - 25); Serial.print(')'); }
    Serial.print(F(" | "));
    for (byte a = 0; a < N_ACTIONS; a++) {
      Serial.print(Q[s][a]);
      Serial.print(a < N_ACTIONS - 1 ? ' ' : '\n');
    }
  }
}

void printHistory() {
  Serial.println(F("step,avg_reward"));
  for (int i = 0; i < historyCount; i++) {
    int average10;
    EEPROM.get(ADDR_HISTORY + i * 2, average10);
    Serial.print((long)(i + 1) * BLOCK);
    Serial.print(',');
    Serial.println(average10 / 10.0);
  }
}

void handleCommand(char c) {
  if (c == 'm' || c == 't' || c == 'r' || c == 'x') { mode = c; stopCar(); }
  else if (c == 'q') { stopCar(); mode = 'x'; printTable(); }
  else if (c == 'h') { stopCar(); mode = 'x'; printHistory(); }
  else if (c == 'p') { stopCar(); mode = 'x'; loadPretrained(); Serial.println(F("pretrained table loaded")); }
  else if (c == 'c') { stopCar(); mode = 'x'; clearAll(); Serial.println(F("cleared")); }
}

// ---------- Main ----------
void setup() {
  Serial.begin(9600);
  pinMode(enA, OUTPUT); pinMode(enB, OUTPUT);
  pinMode(in1, OUTPUT); pinMode(in2, OUTPUT);
  pinMode(in3, OUTPUT); pinMode(in4, OUTPUT);
  pinMode(servo, OUTPUT); digitalWrite(servo, LOW);
  pinMode(pump, OUTPUT); digitalWrite(pump, LOW);   // pump always off
  stopCar();
  analogWrite(enA, SPEED);
  analogWrite(enB, SPEED);
  randomSeed(analogRead(A3) + micros());            // A3 is not connected
  load();
  Serial.println(F("Commands: m t r x q h p c"));
  for (byte i = 0; i < 50 && !Serial.available(); i++) delay(100);
}

void loop() {
  if (Serial.available()) handleCommand(Serial.read());
  if (mode == 'x') return;

  readSensors();
  if (mode == 'm') {
    Serial.print(F("L ")); Serial.print(sL);
    Serial.print(F("  F ")); Serial.print(sF);
    Serial.print(F("  R ")); Serial.println(sR);
    delay(300);
    return;
  }

  bool training = (mode == 't' && epsilon > EPS_MIN);
  byte s = getState();
  bool wasAtGoal = atGoal();
  int scoreBefore = flameScore();
  byte a = chooseAction(s, training);
  doAction(a);
  readSensors();
  countLostSteps();
  if (!training) return;

  int reward = getReward(a, wasAtGoal, scoreBefore);
  learn(s, a, reward, getState());
  epsilon *= EPS_DECAY;
  record(reward);
  if (epsilon <= EPS_MIN) { save(); Serial.println(F("training done")); }
}
