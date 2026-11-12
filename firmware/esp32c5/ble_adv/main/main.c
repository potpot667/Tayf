/*
 * Tayf test transmitter: ESP32-C5 sends BLE advertising packets (GFSK, 1 Mb/s, BT 0.5,
 * h ~0.5) on ONE advertising channel at a fixed interval, so the HackRF sees a known GFSK
 * signal at a known frequency:
 *     channel 37 = 2402 MHz (map 0x01), 38 = 2426 MHz (0x02), 39 = 2480 MHz (0x04).
 * Non-connectable, name "TAYF-BLE": phones may list it in a BLE scanner (a handy check).
 *
 * NOT YET COMPILED (ESP-IDF is not installed on the Tayf PC). Needs ESP-IDF >= 5.5.2 (first release with official ESP32-C5 support),
 * NimBLE enabled (sdkconfig.defaults does this).
 */
#include "esp_log.h"
#include "nvs_flash.h"
#include "nimble/nimble_port.h"
#include "nimble/nimble_port_freertos.h"
#include "host/ble_hs.h"

/* ---------------- edit these, rebuild, flash ---------------- */
#define TAYF_CHANNEL_MAP  0x01   /* 0x01 = ch 37 (2402 MHz) only                         */
#define TAYF_INTERVAL_MS  20     /* advertising interval (BLE adds 0-10 ms random delay) */
/* ------------------------------------------------------------- */

static const char *TAG = "tayf_ble";

static void adv_start(void)
{
    struct ble_hs_adv_fields f = { 0 };
    static const char name[] = "TAYF-BLE";
    f.flags = BLE_HS_ADV_F_DISC_GEN | BLE_HS_ADV_F_BREDR_UNSUP;
    f.name = (uint8_t *)name;
    f.name_len = sizeof name - 1;
    f.name_is_complete = 1;
    int rc = ble_gap_adv_set_fields(&f);
    if (rc) { ESP_LOGE(TAG, "adv fields rc=%d", rc); return; }

    struct ble_gap_adv_params p = { 0 };
    p.conn_mode = BLE_GAP_CONN_MODE_NON;
    p.disc_mode = BLE_GAP_DISC_MODE_GEN;
    p.itvl_min = p.itvl_max = (uint16_t)(TAYF_INTERVAL_MS * 1000 / 625);   /* units of 0.625 ms (BLE spec) */
    p.channel_map = TAYF_CHANNEL_MAP;
    rc = ble_gap_adv_start(BLE_OWN_ADDR_PUBLIC, NULL, BLE_HS_FOREVER, &p, NULL, NULL);
    ESP_LOGI(TAG, "advertising on map 0x%02x every %d ms: rc=%d", TAYF_CHANNEL_MAP, TAYF_INTERVAL_MS, rc);
}

static void on_sync(void) { adv_start(); }

static void host_task(void *arg)
{
    nimble_port_run();
    nimble_port_freertos_deinit();
}

void app_main(void)
{
    ESP_ERROR_CHECK(nvs_flash_init());
    int err = nimble_port_init();                 /* 0 = OK (int or esp_err_t depending on IDF version) */
    if (err != 0) { ESP_LOGE(TAG, "nimble_port_init failed: %d", err); return; }
    ble_hs_cfg.sync_cb = on_sync;
    nimble_port_freertos_init(host_task);
}
