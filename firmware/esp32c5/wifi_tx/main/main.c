/*
 * Tayf test transmitter: ESP32-C5 sends identical Wi-Fi frames on ONE fixed channel at a
 * fixed rate and interval, so the HackRF recording has a known label (OFDM or DSSS), a known
 * frequency, packet length and duty cycle.
 *
 * Frames: vendor-specific ACTION frames to broadcast from a locally administered address
 * (02:54:41:59:46:00, "TAYF"). They join no network and disturb nobody; any Wi-Fi device just
 * ignores them. Low TX power (10 dBm) is plenty at 1-3 m from the HackRF.
 *
 * NOT YET COMPILED (ESP-IDF is not installed on the Tayf PC). Needs ESP-IDF >= 5.5.2 (first release with official ESP32-C5 support).
 * API checked against ESP-IDF release/v5.5 and master headers (2026-11-12): esp_wifi_config_80211_tx
 * before esp_wifi_start, esp_wifi_set_max_tx_power after it, frame length 24..1500 bytes.
 * First run: check the boot log for "rate config OK" and confirm the spectrum on Tayf
 * (docs/phase4_real_data_plan.md, section 3.1) BEFORE labelling anything.
 */
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_log.h"
#include "nvs_flash.h"

/* ---------------- edit these, rebuild, flash ---------------- */
#define TAYF_BAND_5GHZ   0      /* 0 = 2.4 GHz, 1 = 5 GHz                                     */
#define TAYF_CHANNEL     6      /* 2.4 GHz: 1..11 (ch 6 = 2437 MHz); 5 GHz: 36/40/44/48 (5180..5240 MHz) */
#define TAYF_MODE        1      /* 1 = OFDM 6 Mb/s (11g / 11a), 0 = DSSS 1 Mb/s (11b, 2.4 GHz only) */
#define TAYF_PAYLOAD     1000   /* bytes after the header: sets the packet duration            */
#define TAYF_INTERVAL_MS 5      /* time between frames: sets the duty cycle                    */
#define TAYF_TX_POWER_Q  40     /* max TX power in 0.25 dBm units (40 = 10 dBm)                */
/* ------------------------------------------------------------- */

static const char *TAG = "tayf_wifi";
static uint8_t frame[24 + 4 + TAYF_PAYLOAD];

static void build_frame(void)
{
    static const uint8_t hdr[24] = {
        0xd0, 0x00,                         /* frame control: management, ACTION        */
        0x00, 0x00,                         /* duration                                 */
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, /* addr1: broadcast                         */
        0x02, 0x54, 0x41, 0x59, 0x46, 0x00, /* addr2: locally administered "TAYF"       */
        0x02, 0x54, 0x41, 0x59, 0x46, 0x00, /* addr3                                    */
        0x00, 0x00,                         /* sequence (filled by the driver)          */
    };
    memcpy(frame, hdr, sizeof hdr);
    frame[24] = 0x7f;                       /* category: vendor specific                */
    frame[25] = 0x02; frame[26] = 0x54; frame[27] = 0x41;   /* (local) OUI          */
    for (int i = 0; i < TAYF_PAYLOAD; i++) frame[28 + i] = (uint8_t)(i * 37 + 11);  /* fixed pseudo-random bytes */
}

void app_main(void)
{
    ESP_ERROR_CHECK(nvs_flash_init());
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));   /* station, not connected (SoftAP rate config is reported broken on C5) */

    /* TX rate / PHY mode: must be set after init and before start */
    wifi_tx_rate_config_t rc = { 0 };
#if TAYF_BAND_5GHZ
    rc.phymode = WIFI_PHY_MODE_11A;  rc.rate = WIFI_PHY_RATE_6M;
#elif TAYF_MODE
    rc.phymode = WIFI_PHY_MODE_11G;  rc.rate = WIFI_PHY_RATE_6M;
#else
    rc.phymode = WIFI_PHY_MODE_11B;  rc.rate = WIFI_PHY_RATE_1M_L;
#endif
    esp_err_t e = esp_wifi_config_80211_tx(WIFI_IF_STA, &rc);
    ESP_LOGW(TAG, "rate config %s (%s)", e == ESP_OK ? "OK" : "FAILED", esp_err_to_name(e));

    ESP_ERROR_CHECK(esp_wifi_start());
#if TAYF_BAND_5GHZ
    ESP_ERROR_CHECK(esp_wifi_set_band_mode(WIFI_BAND_MODE_5G_ONLY));
#else
    ESP_ERROR_CHECK(esp_wifi_set_band_mode(WIFI_BAND_MODE_2G_ONLY));
#endif
    ESP_ERROR_CHECK(esp_wifi_set_channel(TAYF_CHANNEL, WIFI_SECOND_CHAN_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_max_tx_power(TAYF_TX_POWER_Q));
    build_frame();
    ESP_LOGI(TAG, "TX: band %s, channel %d, %s, %d-byte payload every %d ms",
             TAYF_BAND_5GHZ ? "5 GHz" : "2.4 GHz", TAYF_CHANNEL,
             (TAYF_BAND_5GHZ || TAYF_MODE) ? "OFDM 6 Mb/s" : "DSSS 1 Mb/s", TAYF_PAYLOAD, TAYF_INTERVAL_MS);

    uint32_t n = 0, fails = 0;
    while (1) {
        if (esp_wifi_80211_tx(WIFI_IF_STA, frame, sizeof frame, true) != ESP_OK) fails++;
        if (++n % 1000 == 0) ESP_LOGI(TAG, "%lu frames sent, %lu refused", (unsigned long)n, (unsigned long)fails);
        vTaskDelay(pdMS_TO_TICKS(TAYF_INTERVAL_MS));
    }
}
