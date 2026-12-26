### Upgrade notes

- **Photo search waits for you before downloading its models.** Turning on search by meaning no longer downloads the photo models. To use built-in photo search, select **Build visual index** in Settings or run `msgvault multimodal build`; the first download is up to 710 MB. If the photo models are already on this computer, photo search builds on schedule without you starting it, including after you change which accounts or message types it covers.
