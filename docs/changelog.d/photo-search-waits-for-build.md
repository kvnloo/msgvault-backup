### Upgrade notes

- **Photo search waits for you before downloading its models.** Turning on search by meaning no longer downloads the photo models. To use built-in photo search, select **Build visual index** in Settings or run `msgvault multimodal build`; the first download is up to 710 MB. If photo search was already set up, it keeps working. If you changed which accounts or message types it covers, build once more.
