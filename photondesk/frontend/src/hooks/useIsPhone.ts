// Phone layout (G7): below 768 px wide, or a phone held sideways.

import { useEffect, useState } from "react";

const PHONE_QUERY = "(max-width: 767px), (pointer: coarse) and (max-height: 500px)";

export function useIsPhone(): boolean {
  const [phone, setPhone] = useState(() => typeof window !== "undefined" && !!window.matchMedia?.(PHONE_QUERY).matches);
  useEffect(() => {
    const query = window.matchMedia?.(PHONE_QUERY);
    if (!query) return;
    const update = () => setPhone(query.matches);
    update();
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);
  return phone;
}
