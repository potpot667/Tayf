/*
 * Tayf test transmitter (Arduino, ESP32-C5): identical Wi-Fi frames on ONE channel at a fixed
 * rate and interval, so the HackRF recording has a known label (OFDM or DSSS).
 *
 * Frames: vendor-specific ACTION frames to broadcast from a made-up local address
 * (02:54:41:59:46:00, "TAYF"). They join no network; other devices ignore them. 10 dBm.
 *
 * Needs: Arduino IDE + "esp32 by Espressif Systems" 3.3.0 or newer. Board "ESP32C5 Dev Module".
 * Serial Monitor at 115200 baud. NOT YET COMPILED: if it fails, copy the "error:" lines to Claude.
 */
#include <WiFi.h>
#include "esp_wifi.h"

/* ---------------- edit these, upload again ---------------- */
#define TAYF_CHANNEL     6      // 2.4 GHz channel 1..11 (6 = 2437 MHz)
#define TAYF_MODE        1      // 1 = OFDM 6 Mb/s (802.11g), 0 = DSSS 1 Mb/s (802.11b)
#define TAYF_PAYLOAD     1000   // bytes: sets the packet length (~1.4 ms OFDM, ~8.5 ms DSSS)
#define TAYF_INTERVAL_MS 5      // time between frames (use 20 for DSSS)
#define TAYF_TX_POWER_Q  40     // max TX power in 0.25 dBm units (40 = 10 dBm)
/* ---------------------------------------------------------- */

static uint8_t frame[24 + 4 + TAYF_PAYLOAD];
static uint32_t sent = 0, refused = 0;

void buildFrame() {
  const uint8_t hdr[24] = {
    0xd0, 0x00, 0x00, 0x00,                         // frame control: management/ACTION, duration
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff,             // addr1: broadcast
    0x02, 0x54, 0x41, 0x59, 0x46, 0x00,             // addr2: locally administered "TAYF"
    0x02, 0x54, 0x41, 0x59, 0x46, 0x00,             // addr3
    0x00, 0x00 };                                   // sequence (filled by the driver)
  memcpy(frame, hdr, sizeof hdr);
  frame[24] = 0x7f; frame[25] = 0x02; frame[26] = 0x54; frame[27] = 0x41;   // vendor-specific category + local OUI
  for (int i = 0; i < TAYF_PAYLOAD; i++) frame[28 + i] = (uint8_t)(i * 37 + 11);
}

void setup() {
  Serial.begin(115200);
  delay(1000);
  WiFi.mode(WIFI_STA);                 // initialises the Wi-Fi driver (station, never connects)
  WiFi.disconnect();
  esp_wifi_stop();                     // the TX rate must be set between init and start
  wifi_tx_rate_config_t rc = {};
  rc.phymode = TAYF_MODE ? WIFI_PHY_MODE_11G : WIFI_PHY_MODE_11B;
  rc.rate    = TAYF_MODE ? WIFI_PHY_RATE_6M  : WIFI_PHY_RATE_1M_L;
  esp_err_t e = esp_wifi_config_80211_tx(WIFI_IF_STA, &rc);
  Serial.printf("TAYF-WIFI: rate config %s (%s)\n", e == ESP_OK ? "OK" : "FAILED", esp_err_to_name(e));
  esp_wifi_start();
  esp_wifi_set_band_mode(WIFI_BAND_MODE_2G_ONLY);
  esp_wifi_set_channel(TAYF_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_max_tx_power(TAYF_TX_POWER_Q);
  buildFrame();
  Serial.printf("TAYF-WIFI: channel %d (%d MHz), %s, %d-byte payload every %d ms\n", TAYF_CHANNEL,
                2407 + 5 * TAYF_CHANNEL, TAYF_MODE ? "OFDM 6 Mb/s" : "DSSS 1 Mb/s", TAYF_PAYLOAD, TAYF_INTERVAL_MS);
}

void loop() {
  if (esp_wifi_80211_tx(WIFI_IF_STA, frame, sizeof frame, true) == ESP_OK) sent++; else refused++;
  if ((sent + refused) % 1000 == 0) Serial.printf("TAYF-WIFI: %lu frames sent, %lu refused\n", (unsigned long)sent, (unsigned long)refused);
  delay(TAYF_INTERVAL_MS);
}
