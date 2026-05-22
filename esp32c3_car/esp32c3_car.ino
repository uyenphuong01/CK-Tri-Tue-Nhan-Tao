/*
  ESP32-C3 | Điều khiển xe qua WebSocket + L298N + HC-SR04 + Đèn + Còi
  ─────────────────────────────────────────────────────────────────────
  Sơ đồ nối:
  ┌──────────────┬──────────────┐
  │  Thiết bị    │  ESP32-C3    │
  ├──────────────┼──────────────┤
  │  L298N IN1   │  GPIO 2      │
  │  L298N IN2   │  GPIO 3      │
  │  L298N IN3   │  GPIO 4      │
  │  L298N IN4   │  GPIO 5      │
  │  L298N ENA   │  GPIO 6      │
  │  L298N ENB   │  GPIO 7      │
  │  HC-SR04 TRIG│  GPIO 8      │
  │  HC-SR04 ECHO│  GPIO 9      │
  │  Đèn LED (+) │  GPIO 10     │
  │  Còi (+)     │  GPIO 20     │
  └──────────────┴──────────────┘
*/

#include <WiFi.h>
#include <ArduinoWebsockets.h>
using namespace websockets;

// ── WiFi ───────────────────────────────────────
const char* WIFI_SSID = "Redmi 10";
const char* WIFI_PASS = "00000000";

// ── WebSocket ──────────────────────────────────
const uint16_t WS_PORT = 8765;
WebsocketsServer server;
WebsocketsClient client;
bool clientConnected = false;

// ── Chân GPIO ──────────────────────────────────
#define IN1    2
#define IN2    3
#define ENA    6
#define IN3    4
#define IN4    5
#define ENB    7
#define TRIG   8
#define ECHO   1
#define LED    19
#define BUZZER 10

// ── Tốc độ ─────────────────────────────────────
#define SPEED_NORMAL  200
#define SPEED_TURN    80
#define SPEED_BACK    250

// ── Ngưỡng vật cản ─────────────────────────────
#define OBSTACLE_CM     20      // phát hiện khi nhỏ hơn ngưỡng này
#define SAFE_CM         25      // dừng lùi khi đạt khoảng cách này

// ── Thời gian ──────────────────────────────────
#define BEEP_DURATION_MS  3000  // hú còi 3 giây trước khi lùi
#define BEEP_INTERVAL_MS  200   // chu kỳ bật/tắt còi khi hú
#define SONAR_INTERVAL_MS 100   // đọc sonar mỗi 100ms

// ══════════════════════════════════════════════
//  STATE MACHINE TRÁNH VẬT CẢN
//  NONE     – bình thường, chờ lệnh
//  BEEPING  – phát hiện vật cản, đang hú còi 3s
//  REVERSING– đang tự lùi cho đến khi đủ khoảng trống
// ══════════════════════════════════════════════
enum ObstacleState { NONE, BEEPING, REVERSING };
ObstacleState obstacleState = NONE;

unsigned long obstacleStartMs = 0;   // thời điểm phát hiện vật cản
unsigned long lastBuzzerMs    = 0;   // chu kỳ bật/tắt còi
bool          buzzerOn        = false;

// ── Trạng thái chung ───────────────────────────
bool isReady  = false;
bool isMoving = false;

// ── Biến thời gian sonar ───────────────────────
unsigned long lastSonarMs = 0;


// ══════════════════════════════════════════════
//  MOTOR
// ══════════════════════════════════════════════
void motorStop() {
  digitalWrite(IN1, LOW); digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW); digitalWrite(IN4, LOW);
  analogWrite(ENA, 0);    analogWrite(ENB, 0);
  isMoving = false;
}

void motorForward() {
  digitalWrite(IN1, HIGH); digitalWrite(IN2, LOW);
  digitalWrite(IN3, HIGH); digitalWrite(IN4, LOW);
  analogWrite(ENA, SPEED_NORMAL); analogWrite(ENB, SPEED_NORMAL);
  isMoving = true;
}

void motorBackward() {
  digitalWrite(IN1, LOW);  digitalWrite(IN2, HIGH);
  digitalWrite(IN3, LOW);  digitalWrite(IN4, HIGH);
  analogWrite(ENA, SPEED_BACK); analogWrite(ENB, SPEED_BACK);
  isMoving = true;
}

void motorLeft() {
  digitalWrite(IN3, HIGH); digitalWrite(IN4, LOW);
  analogWrite(ENA, SPEED_TURN); analogWrite(ENB, SPEED_TURN);
  isMoving = true;
}

void motorRight() {
  digitalWrite(IN1, HIGH); digitalWrite(IN2, LOW);
  analogWrite(ENA, SPEED_TURN); analogWrite(ENB, SPEED_TURN);
  isMoving = true;
}


// ══════════════════════════════════════════════
//  HC-SR04
// ══════════════════════════════════════════════
float readDistanceCm() {
  digitalWrite(TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG, LOW);
  long duration = pulseIn(ECHO, HIGH, 25000);
  if (duration == 0) return 999.0;   // không có phản hồi → coi như trống
  return duration * 0.034 / 2.0;
}


// ══════════════════════════════════════════════
//  BEEP 1 LẦN (dùng ở setup/on)
// ══════════════════════════════════════════════
void beepOnce(int ms = 150) {
  digitalWrite(BUZZER, HIGH);
  delay(ms);
  digitalWrite(BUZZER, LOW);
}


// ══════════════════════════════════════════════
//  STATE MACHINE: XỬ LÝ VẬT CẢN (gọi mỗi loop)
//
//  NONE      → phát hiện vật cản → BEEPING
//  BEEPING   → hết 3s            → REVERSING (bắt đầu lùi)
//  REVERSING → dist >= SAFE_CM   → NONE (dừng, chờ lệnh)
// ══════════════════════════════════════════════
void updateObstacleResponse() {
  unsigned long now = millis();

  switch (obstacleState) {

    case NONE:
      // Không làm gì thêm – sonar check ở loop()
      break;

    // ── Đang hú còi ──────────────────────────
    case BEEPING:
      // Bật/tắt còi theo chu kỳ BEEP_INTERVAL_MS
      if (now - lastBuzzerMs >= BEEP_INTERVAL_MS) {
        lastBuzzerMs = now;
        buzzerOn     = !buzzerOn;
        digitalWrite(BUZZER, buzzerOn ? HIGH : LOW);
      }

      // Sau BEEP_DURATION_MS → chuyển sang lùi
      if (now - obstacleStartMs >= BEEP_DURATION_MS) {
        digitalWrite(BUZZER, LOW);
        buzzerOn = false;
        Serial.println("[OBSTACLE] Bắt đầu lùi…");
        motorBackward();
        obstacleState = REVERSING;
        if (clientConnected) client.send("OBSTACLE:reversing");
      }
      break;

    // ── Đang lùi ─────────────────────────────
    case REVERSING:
      // Đọc sonar mỗi SONAR_INTERVAL_MS khi đang lùi
      if (now - lastSonarMs >= SONAR_INTERVAL_MS) {
        lastSonarMs = now;
        float dist  = readDistanceCm();
        Serial.printf("[REVERSE] %.1f cm (cần >= %d cm)\n", dist, SAFE_CM);

        if (dist >= SAFE_CM) {
          // Đã đủ khoảng trống – dừng lại, chờ lệnh
          motorStop();
          obstacleState = NONE;
          Serial.println("[OBSTACLE] Đã an toàn – chờ lệnh tiếp theo");
          if (clientConnected) client.send("OBSTACLE:cleared");
        }
      }
      break;
  }
}


// ══════════════════════════════════════════════
//  XỬ LÝ LỆNH TỪ PYTHON
// ══════════════════════════════════════════════
void handleCommand(String cmd) {
  cmd.trim(); cmd.toLowerCase();
  Serial.print("[CMD] "); Serial.println(cmd);

  // Lệnh "on" và "stop" luôn được chấp nhận bất kể trạng thái
  if (cmd == "on") {
    isReady       = true;
    obstacleState = NONE;
    digitalWrite(BUZZER, LOW);
    buzzerOn = false;
    motorStop();
    digitalWrite(LED, HIGH);
    beepOnce(150);
    Serial.println("[INFO] Xe sẵn sàng");
    if (clientConnected) client.send("ACK:on - READY");
    return;
  }

  if (cmd == "stop") {
    motorStop();
    obstacleState = NONE;
    digitalWrite(BUZZER, LOW);
    buzzerOn = false;
    Serial.println("[INFO] Dừng");
    if (clientConnected) client.send("ACK:stop");
    return;
  }

  // Chưa kích hoạt
  if (!isReady) {
    Serial.println("[WARN] Chưa ON – bỏ qua: " + cmd);
    if (clientConnected) client.send("REJECT:not_ready");
    return;
  }

  // Đang xử lý vật cản → bỏ qua lệnh di chuyển
  if (obstacleState != NONE) {
    Serial.println("[WARN] Đang tránh vật cản – bỏ qua: " + cmd);
    if (clientConnected) client.send("REJECT:obstacle_handling");
    return;
  }

  if      (cmd == "go")    motorForward();
  else if (cmd == "left")  motorLeft();
  else if (cmd == "right") motorRight();
  else if (cmd == "down")  motorBackward();
  else {
    Serial.println("[WARN] Lệnh không xác định: " + cmd);
    return;
  }

  if (clientConnected) client.send("ACK:" + cmd);
}


// ══════════════════════════════════════════════
//  SETUP
// ══════════════════════════════════════════════
void setup() {
  Serial.begin(115200);
  delay(500);

  pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT);
  pinMode(ENA, OUTPUT); pinMode(ENB, OUTPUT);
  motorStop();

  pinMode(TRIG,   OUTPUT);
  pinMode(ECHO,   INPUT);
  pinMode(LED,    OUTPUT);
  pinMode(BUZZER, OUTPUT);
  digitalWrite(LED,    LOW);
  digitalWrite(BUZZER, LOW);

  Serial.print("\n[WiFi] Kết nối: "); Serial.println(WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  int tries = 0;
  while (WiFi.status() != WL_CONNECTED && tries < 30) {
    delay(500); Serial.print("."); tries++;
  }
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("\n[ERROR] Không kết nối WiFi! Reset...");
    ESP.restart();
  }
  Serial.println("\n[WiFi] IP: " + WiFi.localIP().toString());

  server.listen(WS_PORT);
  Serial.printf("[WS]   Lắng nghe cổng %d\n", WS_PORT);

  client.onMessage([](WebsocketsMessage msg) {
    if (msg.type() == MessageType::Text) {
      handleCommand(msg.data());
    }
  });

  Serial.println("────────────────────────────────");
  Serial.println("  Chờ lệnh từ Python...");
  Serial.println("────────────────────────────────");
}


// ══════════════════════════════════════════════
//  LOOP
// ══════════════════════════════════════════════
void loop() {

  // 1. Chấp nhận client mới
  if (!clientConnected && server.poll()) {
    client = server.accept();
    if (client.available()) {
      clientConnected = true;
      client.onMessage([](WebsocketsMessage msg) {
        if (msg.type() == MessageType::Text) {
          handleCommand(msg.data());
        }
      });
      Serial.println("[WS] Client kết nối");
      client.send("READY");
    }
  }

  // 2. Xử lý tin nhắn WebSocket
  if (clientConnected) client.poll();

  // 3. Kiểm tra ngắt kết nối
  if (clientConnected && !client.available()) {
    Serial.println("[WS] Client ngắt kết nối");
    clientConnected = false;
    motorStop();
    isReady       = false;
    obstacleState = NONE;
    digitalWrite(LED,    LOW);
    digitalWrite(BUZZER, LOW);
    buzzerOn = false;
  }

  // 4. Đọc sonar khi đang di chuyển bình thường (NONE state)
  //    Khi REVERSING, sonar được đọc bên trong updateObstacleResponse()
  if (obstacleState == NONE && isReady && isMoving) {
    unsigned long now = millis();
    if (now - lastSonarMs >= SONAR_INTERVAL_MS) {
      lastSonarMs = now;
      float dist  = readDistanceCm();
      Serial.printf("[SONAR] %.1f cm\n", dist);

      if (dist < OBSTACLE_CM) {
        // Phát hiện vật cản → dừng ngay, chuyển sang BEEPING
        motorStop();
        obstacleState    = BEEPING;
        obstacleStartMs  = now;
        lastBuzzerMs     = now;
        buzzerOn         = false;
        Serial.printf("[OBSTACLE] Phát hiện vật cản (%.1f cm)! Hú còi 3s…\n", dist);
        if (clientConnected) client.send("OBSTACLE:detected");
      }
    }
  }

  // 5. Cập nhật state machine tránh vật cản
  updateObstacleResponse();
}
