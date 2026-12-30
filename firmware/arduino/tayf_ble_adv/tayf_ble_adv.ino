/*
 * Tayf test transmitter (Arduino, ESP32-C5): BLE advertising named "TAYF-BLE".
 *
 * BLE advertising = GFSK, 1 Mb/s, BT 0.5, h ~0.5, ~0.3 ms packets.
 * Each advertising event sends one packet on each of the three advertising channels:
 *   ch 37 = 2402 MHz, ch 38 = 2426 MHz, ch 39 = 2480 MHz.
 * Tayf records only 2402 MHz (frequency 2396 MHz, 20 MS/s), so it sees one packet per event.
 *
 * Needs: Arduino IDE + "esp32 by Espressif Systems" version 3.3.0 or newer (first with ESP32-C5).
 * Board: Tools -> Board -> esp32 -> "ESP32C5 Dev Module". Serial Monitor at 115200 baud.
 * NOT YET COMPILED. If it fails, copy the first "error:" lines to Claude.
 */
#include <BLEDevice.h>
#include <BLEAdvertising.h>

const uint16_t INTERVAL_MS = 20;      // advertising interval (BLE adds 0-10 ms random delay)

void setup() {
  Serial.begin(115200);
  delay(1000);
  BLEDevice::init("TAYF-BLE");
  BLEAdvertising *adv = BLEDevice::getAdvertising();
  BLEAdvertisementData data;
  data.setFlags(0x06);                // general discoverable, BR/EDR not supported
  data.setName("TAYF-BLE");
  adv->setAdvertisementData(data);
  adv->setScanResponse(false);
  uint16_t itvl = (uint16_t)(INTERVAL_MS * 1000UL / 625);   // units of 0.625 ms (BLE spec)
  adv->setMinInterval(itvl);
  adv->setMaxInterval(itvl);
  BLEDevice::startAdvertising();
  Serial.printf("TAYF-BLE: advertising every %u ms on ch 37/38/39 (2402/2426/2480 MHz)\n", INTERVAL_MS);
}

void loop() {
  rgbLedWrite(RGB_BUILTIN, 0, 0, 20);   // dim blue: running
  delay(100);
  rgbLedWrite(RGB_BUILTIN, 0, 0, 0);
  delay(900);
  static int n = 0;
  if (++n % 5 == 0) Serial.printf("TAYF-BLE: still advertising (%lu s)\n", (unsigned long)(millis() / 1000));
}

