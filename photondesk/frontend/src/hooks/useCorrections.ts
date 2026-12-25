// Which runs of a session a later version corrected; asked again when there is another run.

import { useEffect, useState } from "react";
import { getCorrections, type Corrections } from "@/api/scriptReports";

export function useCorrections(sessionId: string, runs?: number): Corrections {
  const [found, setFound] = useState<Corrections>({});
  useEffect(() => {
    let live = true;
    getCorrections(sessionId).then((answer) => { if (live) setFound(answer ?? {}); }, () => {});
    return () => { live = false; };
  }, [sessionId, runs]);
  return found;
}
