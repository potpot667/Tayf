/*
 * Tayf test transmitter (Arduino, ESP32-C5): identical Wi-Fi frames on ONE channel at a fixed
 * rate and interval, so the HackRF recording has a known label (OFDM or DSSS).
 *
 * Two ways to send, chosen automatically:
 *  1. raw 802.11 action frames (esp_wifi_80211_tx) with a fixed rate (esp_wifi_config_80211_tx);
 *  2. if the C5 refuses that rate setting (it returned ESP_FAIL before AND after start on this board,
 *     2026-11-17), ESP-NOW broadcast frames with a per-peer rate (esp_now_set_peer_rate_config).
 *     ESP-NOW frames are also vendor-specific action frames; nothing joins a network.
 * Setup order for the C5 (dual band, Wi-Fi 6): 2.4 GHz only, protocols b/g/n WITHOUT 802.11ax
 * (a fixed rate is impossible with ax), 20 MHz, then the rate.
 *
 * Needs: Arduino IDE + "esp32 by Espressif Systems" 3.3.0+ (compiled with 3.3.12). Board
 * "ESP32C5 Dev Module". Serial Monitor 115200: a status line repeats every ~2.5 s, so nothing
 * depends on catching the start-up lines (the USB serial port reconnects after a reset).
 */
#include <Arduino.h>
#include <WiFi.h>
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_err.h"

// ---------- Experiment settings ----------
#define TAYF_CHANNEL      1    // 1 = 2412, 6 = 2437, 11 = 2462 MHz
#define TAYF_MODE         0     // 1 = OFDM 6 Mb/s (802.11g), 0 = DSSS 1 Mb/s (802.11b)
#define TAYF_PAYLOAD      1000  // bytes: ~1.4 ms on air at 6 Mb/s, ~8.5 ms at 1 Mb/s
#define TAYF_INTERVAL_MS  20     // between frames (use 20 for DSSS)
#define TAYF_TX_POWER_Q   40    // 10 dBm (0.25 dBm units)
// -----------------------------------------
#define TAYF_BUILD "v4"

static uint8_t frame[24 + 4 + TAYF_PAYLOAD];
static uint8_t payload[TAYF_PAYLOAD];
static const uint8_t BCAST[6] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
static uint32_t sent = 0, refused = 0;
static bool ready = false, use_espnow = false;
static const char *st_proto = "-", *st_rate_before = "-", *st_rate_after = "-", *st_espnow = "-";
static uint16_t st_proto_bits = 0;
static uint8_t st_channel = 0;

static bool ok(const char *what, esp_err_t e) {
  Serial.printf("%s: %s\n", what, esp_err_to_name(e));
  return e == ESP_OK;
}

static void buildFrame() {
  const uint8_t hdr[24] = {
    0xd0, 0x00, 0x00, 0x00,                         // frame control: management/ACTION, duration
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff,             // destination: broadcast
    0x02, 0x54, 0x41, 0x59, 0x46, 0x00,             // source: local "TAYF" address
    0x02, 0x54, 0x41, 0x59, 0x46, 0x00,             // BSSID
    0x00, 0x00 };                                   // sequence control (filled by the driver)
  memcpy(frame, hdr, sizeof(hdr));
  frame[24] = 0x7f; frame[25] = 0x02; frame[26] = 0x54; frame[27] = 0x41;   // vendor-specific action
  for (int i = 0; i < TAYF_PAYLOAD; i++) payload[i] = frame[28 + i] = (uint8_t)(i * 37 + 11);
}

static wifi_tx_rate_config_t rateConfig() {
  wifi_tx_rate_config_t rc = {};
  rc.phymode = TAYF_MODE ? WIFI_PHY_MODE_11G : WIFI_PHY_MODE_11B;
  rc.rate    = TAYF_MODE ? WIFI_PHY_RATE_6M  : WIFI_PHY_RATE_1M_L;
  rc.ersu = false;
  rc.dcm = false;
  return rc;
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n=== TAYF Wi-Fi Experiment " TAYF_BUILD " ===");

  if (!WiFi.mode(WIFI_STA)) { Serial.println("WiFi.mode FAILED"); return; }
  WiFi.disconnect();
  if (!ok("Band 2.4 GHz only", esp_wifi_set_band_mode(WIFI_BAND_MODE_2G_ONLY))) return;
  wifi_protocols_t protocols = {};
  protocols.ghz_2g = WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;   // no 802.11ax
  esp_err_t e = esp_wifi_set_protocols(WIFI_IF_STA, &protocols);
  st_proto = esp_err_to_name(e);
  if (!ok("Protocols b/g/n (no ax)", e)) return;
  wifi_bandwidths_t bw = {};
  bw.ghz_2g = WIFI_BW_HT20;
  bw.ghz_5g = WIFI_BW_HT20;
  if (!ok("Bandwidth 20 MHz", esp_wifi_set_bandwidths(WIFI_IF_STA, &bw))) return;

  // Rate, attempt 1: before start (as the documentation says)
  wifi_tx_rate_config_t rc = rateConfig();
  if (!ok("WiFi stop", esp_wifi_stop())) return;
  e = esp_wifi_config_80211_tx(WIFI_IF_STA, &rc);
  st_rate_before = esp_err_to_name(e);
  ok("Rate config before start", e);
  if (!ok("WiFi start", esp_wifi_start())) return;
  if (!ok("Channel", esp_wifi_set_channel(TAYF_CHANNEL, WIFI_SECOND_CHAN_NONE))) return;
  esp_wifi_set_max_tx_power(TAYF_TX_POWER_Q);

  // Rate, attempt 2: after start
  bool rate_ok = (e == ESP_OK);
  if (!rate_ok) {
    e = esp_wifi_config_80211_tx(WIFI_IF_STA, &rc);
    st_rate_after = esp_err_to_name(e);
    rate_ok = ok("Rate config after start", e);
  }

  // Fallback: ESP-NOW broadcast with a per-peer rate
  if (!rate_ok) {
    use_espnow = true;
    if (!ok("ESP-NOW init", esp_now_init())) { st_espnow = "init failed"; return; }
    esp_now_peer_info_t peer = {};
    memcpy(peer.peer_addr, BCAST, 6);
    peer.channel = 0;                               // the current channel
    peer.ifidx = WIFI_IF_STA;
    peer.encrypt = false;
    if (!ok("ESP-NOW add broadcast peer", esp_now_add_peer(&peer))) { st_espnow = "add peer failed"; return; }
    esp_now_rate_config_t nrc = rc;
    e = esp_now_set_peer_rate_config(BCAST, &nrc);
    st_espnow = esp_err_to_name(e);
    if (!ok("ESP-NOW peer rate", e)) return;      // no verified rate: do not transmit a wrong label
  }

  uint8_t ch = 0; wifi_second_chan_t second;
  wifi_protocols_t now = {};
  esp_wifi_get_channel(&ch, &second);
  esp_wifi_get_protocols(WIFI_IF_STA, &now);
  st_proto_bits = now.ghz_2g;
  st_channel = ch;
  if (ch != TAYF_CHANNEL) { Serial.println("TX disabled: channel mismatch"); return; }
  buildFrame();
  ready = true;
}

static void status(const char *what) {
  Serial.printf("TAYF-WIFI %s | %s | path %s | protocols %s (bits 0x%02X) | rate before %s, after %s | espnow rate %s | ch %u (%d MHz) | %lu sent, %lu refused\n",
                TAYF_BUILD, what, use_espnow ? "ESP-NOW" : "raw 80211_tx", st_proto, st_proto_bits,
                st_rate_before, st_rate_after, st_espnow, st_channel, 2407 + 5 * st_channel,
                (unsigned long)sent, (unsigned long)refused);
}

void loop() {
  if (!ready) { status("SETUP STOPPED, not transmitting"); delay(3000); return; }
  esp_err_t err = use_espnow ? esp_now_send(BCAST, payload, TAYF_PAYLOAD)
                             : esp_wifi_80211_tx(WIFI_IF_STA, frame, sizeof(frame), true);
  if (err == ESP_OK) sent++;
  else if (++refused <= 5) Serial.printf("TX refused: %s\n", esp_err_to_name(err));
  if ((sent + refused) % 500 == 0) status(TAYF_MODE ? "OFDM 6M" : "DSSS 1M");
  delay(TAYF_INTERVAL_MS);
}
