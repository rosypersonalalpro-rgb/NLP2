from typing import Any, Text, Dict, List
from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
import requests
import json


# ==========================================================
# 1️⃣ Action: Ambil Harga Produk (POST)
# ==========================================================
class ActionGetHarga(Action):
    def name(self) -> Text:
        return "item_action"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        print("Masuk ke ActionGetHarga")

        nama_item = tracker.get_slot("item")

        if not nama_item:
            dispatcher.utter_message(text="Mohon sebutkan nama produk yang ingin Anda tanyakan.")
            return []

        url = "http://localhost:4000/harga"
        payload = {"nama_item": nama_item}

        try:
            response = requests.post(url, json=payload)

            if response.status_code == 200:
                data = response.json()
                nama_produk = data.get("nama_produk", nama_item)
                harga = data.get("harga")

                if harga:
                    dispatcher.utter_message(text=f"Harga {nama_produk} adalah {harga}.")
                else:
                    dispatcher.utter_message(text=f"Maaf, harga untuk {nama_item} tidak ditemukan.")
            else:
                dispatcher.utter_message(text="Gagal mengambil data harga dari server.")

        except requests.exceptions.RequestException as e:
            dispatcher.utter_message(text=f"Terjadi kesalahan koneksi ke server: {e}")

        return []


# ==========================================================
# 2️⃣ Action: Ambil Detail Pesanan Berdasarkan Order ID (GET)
# ==========================================================
class ActionGetOrderDetail(Action):
    def name(self) -> Text:
        return "order_id_action"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        print("Masuk ke ActionGetOrderDetail")

        order_id = tracker.get_slot("order_id")

        if not order_id:
            dispatcher.utter_message(text="Mohon berikan nomor order ID Anda.")
            return []

        url = f"http://localhost:4000/order/{order_id}"

        try:
            response = requests.get(url)

            if response.status_code == 200:
                data = response.json()

                nama_pembeli = data.get("nama_pembeli", "Tidak diketahui")
                status_pesanan = data.get("status_pesanan", "Tidak diketahui")
                detail_pesanan = data.get("detail_pesanan", [])

                msg = f"Detail pesanan untuk Order ID {order_id}:\n"
                msg += f"Nama Pembeli: {nama_pembeli}\n"
                msg += f"Status Pesanan: {status_pesanan}\n\n"
                msg += "Daftar Item:\n"

                total_semua = 0
                for item in detail_pesanan:
                    nama_produk = item.get("nama_produk", "-")
                    harga_satuan = item.get("harga_satuan", 0)
                    jumlah = item.get("jumlah", 0)
                    total_item = item.get("total_item", 0)
                    total_semua += total_item

                    msg += f"- {nama_produk}: {jumlah} x {harga_satuan} = {total_item}\n"

                msg += f"\nTotal seluruhnya: {total_semua}"

                dispatcher.utter_message(text=msg)
            else:
                dispatcher.utter_message(text="Gagal mengambil detail pesanan dari server.")

        except requests.exceptions.RequestException as e:
            dispatcher.utter_message(text=f"Terjadi kesalahan koneksi ke server: {e}")

        return []
