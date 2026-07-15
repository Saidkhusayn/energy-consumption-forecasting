# Public Reference Data

This folder contains small, reviewed datasets that are safe and useful to keep in Git.

## Uzbekistan Public Holidays

`uzbekistan_public_holidays_2022_2024.csv` contains the nine statutory non-working holiday dates for each year covered by the energy dataset. The seven fixed dates come from the Uzbekistan government guidance on non-working holidays. The two religious dates are taken from the year-specific presidential decisions because their Gregorian dates change annually.

Official sources:

- [Statutory non-working holidays](https://gov.uz/oz/advice/728/document/3753)
- [Ramadan Hayit 2022](https://president.uz/oz/lists/view/5165), [2023](https://president.uz/oz/lists/view/6173), and [2024](https://president.uz/oz/lists/view/7150)
- [Qurbon Hayit 2022](https://president.uz/oz/lists/view/5304), [2023](https://president.uz/uz/lists/view/6438), and [2024](https://gov.uz/oz/religions/news/view/13619)

The table records the statutory holiday date only. It does not label transferred weekends or additional non-working days declared around a holiday. The holiday-centered analysis separately examines the three days before and after each listed date.

Defender of the Fatherland Day on January 14 is not included because it is not a statutory non-working day. Add other celebrations only as a separately named analysis group so they are not confused with public holidays.

When extending the date range, add one row per holiday occurrence, use an official source for variable religious dates, retain the source URL in each row, and check for duplicate dates.
