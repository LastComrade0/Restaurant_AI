from exa_py import Exa
exa = Exa(api_key = "4b90624d-55ca-46b2-8218-6b72fe2eb860")
result = exa.search(
  "restaurant open after 10pm sf",
  type = "instant"
)

print(result)