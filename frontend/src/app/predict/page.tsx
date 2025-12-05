"use client"

import { useState } from "react"
import { UserSearch, Loader2, AlertTriangle, CheckCircle2, AlertCircle } from "lucide-react"
import { AppLayout } from "@/components/layout/app-layout"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Badge } from "@/components/ui/badge"
import { Progress } from "@/components/ui/progress"
import { Separator } from "@/components/ui/separator"
import { savePrediction } from "@/lib/prediction-history"
import { API_ENDPOINTS } from "@/lib/api"

interface PredictionResult {
  customer_id: string
  churn_probability: number
  churn_prediction: string
  risk_level: string
  confidence: string
}

export default function PredictPage() {
  const [isLoading, setIsLoading] = useState(false)
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  const [formData, setFormData] = useState({
    customerID: "",
    gender: "Male",
    SeniorCitizen: "0",
    Partner: "No",
    Dependents: "No",
    tenure: "12",
    PhoneService: "Yes",
    MultipleLines: "No",
    InternetService: "Fiber optic",
    OnlineSecurity: "No",
    OnlineBackup: "No",
    DeviceProtection: "No",
    TechSupport: "No",
    StreamingTV: "No",
    StreamingMovies: "No",
    Contract: "Month-to-month",
    PaperlessBilling: "Yes",
    PaymentMethod: "Electronic check",
    MonthlyCharges: "70.00",
    TotalCharges: "840.00",
  })

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setIsLoading(true)
    setError(null)
    setResult(null)

    try {
      const response = await fetch(API_ENDPOINTS.predict, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          customerID: formData.customerID || `CUST-${Date.now()}`,
          gender: formData.gender,
          SeniorCitizen: parseInt(formData.SeniorCitizen),
          Partner: formData.Partner,
          Dependents: formData.Dependents,
          tenure: parseInt(formData.tenure),
          PhoneService: formData.PhoneService,
          MultipleLines: formData.MultipleLines,
          InternetService: formData.InternetService,
          OnlineSecurity: formData.OnlineSecurity,
          OnlineBackup: formData.OnlineBackup,
          DeviceProtection: formData.DeviceProtection,
          TechSupport: formData.TechSupport,
          StreamingTV: formData.StreamingTV,
          StreamingMovies: formData.StreamingMovies,
          Contract: formData.Contract,
          PaperlessBilling: formData.PaperlessBilling,
          PaymentMethod: formData.PaymentMethod,
          MonthlyCharges: parseFloat(formData.MonthlyCharges),
          TotalCharges: parseFloat(formData.TotalCharges),
        }),
      })

      if (!response.ok) throw new Error("Prediction failed")
      const data = await response.json()
      setResult(data)
      
      // Save prediction to history
      savePrediction(data, formData.Contract)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to get prediction")
    } finally {
      setIsLoading(false)
    }
  }

  const updateField = (field: string, value: string) => {
    setFormData((prev) => ({ ...prev, [field]: value }))
  }

  return (
    <AppLayout
      title="Predict Churn"
      description="Enter customer details to predict churn probability"
    >
      <div className="grid gap-6 lg:grid-cols-3">
        {/* Form Card */}
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <UserSearch className="size-5" />
              Customer Information
            </CardTitle>
            <CardDescription>
              Fill in the customer details to get a churn prediction
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleSubmit} className="space-y-6">
              {/* Customer ID */}
              <div className="space-y-2">
                <Label htmlFor="customerID">Customer ID (Optional)</Label>
                <Input
                  id="customerID"
                  placeholder="e.g., CUST-12345"
                  value={formData.customerID}
                  onChange={(e) => updateField("customerID", e.target.value)}
                />
              </div>

              <Separator />

              {/* Demographics */}
              <div>
                <h3 className="mb-4 font-medium">Demographics</h3>
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                  <div className="space-y-2">
                    <Label>Gender</Label>
                    <Select
                      value={formData.gender}
                      onValueChange={(v) => updateField("gender", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Male">Male</SelectItem>
                        <SelectItem value="Female">Female</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Senior Citizen</Label>
                    <Select
                      value={formData.SeniorCitizen}
                      onValueChange={(v) => updateField("SeniorCitizen", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="0">No</SelectItem>
                        <SelectItem value="1">Yes</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Partner</Label>
                    <Select
                      value={formData.Partner}
                      onValueChange={(v) => updateField("Partner", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Yes">Yes</SelectItem>
                        <SelectItem value="No">No</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Dependents</Label>
                    <Select
                      value={formData.Dependents}
                      onValueChange={(v) => updateField("Dependents", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Yes">Yes</SelectItem>
                        <SelectItem value="No">No</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                </div>
              </div>

              <Separator />

              {/* Account Info */}
              <div>
                <h3 className="mb-4 font-medium">Account Information</h3>
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                  <div className="space-y-2">
                    <Label htmlFor="tenure">Tenure (Months)</Label>
                    <Input
                      id="tenure"
                      type="number"
                      min="0"
                      value={formData.tenure}
                      onChange={(e) => updateField("tenure", e.target.value)}
                    />
                  </div>
                  <div className="space-y-2">
                    <Label htmlFor="monthlyCharges">Monthly Charges ($)</Label>
                    <Input
                      id="monthlyCharges"
                      type="number"
                      step="0.01"
                      value={formData.MonthlyCharges}
                      onChange={(e) => updateField("MonthlyCharges", e.target.value)}
                    />
                  </div>
                  <div className="space-y-2">
                    <Label htmlFor="totalCharges">Total Charges ($)</Label>
                    <Input
                      id="totalCharges"
                      type="number"
                      step="0.01"
                      value={formData.TotalCharges}
                      onChange={(e) => updateField("TotalCharges", e.target.value)}
                    />
                  </div>
                </div>
              </div>

              <Separator />

              {/* Services */}
              <div>
                <h3 className="mb-4 font-medium">Services</h3>
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                  <div className="space-y-2">
                    <Label>Phone Service</Label>
                    <Select
                      value={formData.PhoneService}
                      onValueChange={(v) => updateField("PhoneService", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Yes">Yes</SelectItem>
                        <SelectItem value="No">No</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Multiple Lines</Label>
                    <Select
                      value={formData.MultipleLines}
                      onValueChange={(v) => updateField("MultipleLines", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Yes">Yes</SelectItem>
                        <SelectItem value="No">No</SelectItem>
                        <SelectItem value="No phone service">No phone service</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Internet Service</Label>
                    <Select
                      value={formData.InternetService}
                      onValueChange={(v) => updateField("InternetService", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="DSL">DSL</SelectItem>
                        <SelectItem value="Fiber optic">Fiber optic</SelectItem>
                        <SelectItem value="No">No</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Online Security</Label>
                    <Select
                      value={formData.OnlineSecurity}
                      onValueChange={(v) => updateField("OnlineSecurity", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Yes">Yes</SelectItem>
                        <SelectItem value="No">No</SelectItem>
                        <SelectItem value="No internet service">No internet service</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Online Backup</Label>
                    <Select
                      value={formData.OnlineBackup}
                      onValueChange={(v) => updateField("OnlineBackup", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Yes">Yes</SelectItem>
                        <SelectItem value="No">No</SelectItem>
                        <SelectItem value="No internet service">No internet service</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Device Protection</Label>
                    <Select
                      value={formData.DeviceProtection}
                      onValueChange={(v) => updateField("DeviceProtection", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Yes">Yes</SelectItem>
                        <SelectItem value="No">No</SelectItem>
                        <SelectItem value="No internet service">No internet service</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Tech Support</Label>
                    <Select
                      value={formData.TechSupport}
                      onValueChange={(v) => updateField("TechSupport", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Yes">Yes</SelectItem>
                        <SelectItem value="No">No</SelectItem>
                        <SelectItem value="No internet service">No internet service</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Streaming TV</Label>
                    <Select
                      value={formData.StreamingTV}
                      onValueChange={(v) => updateField("StreamingTV", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Yes">Yes</SelectItem>
                        <SelectItem value="No">No</SelectItem>
                        <SelectItem value="No internet service">No internet service</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Streaming Movies</Label>
                    <Select
                      value={formData.StreamingMovies}
                      onValueChange={(v) => updateField("StreamingMovies", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Yes">Yes</SelectItem>
                        <SelectItem value="No">No</SelectItem>
                        <SelectItem value="No internet service">No internet service</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                </div>
              </div>

              <Separator />

              {/* Billing */}
              <div>
                <h3 className="mb-4 font-medium">Billing</h3>
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                  <div className="space-y-2">
                    <Label>Contract</Label>
                    <Select
                      value={formData.Contract}
                      onValueChange={(v) => updateField("Contract", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Month-to-month">Month-to-month</SelectItem>
                        <SelectItem value="One year">One year</SelectItem>
                        <SelectItem value="Two year">Two year</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Paperless Billing</Label>
                    <Select
                      value={formData.PaperlessBilling}
                      onValueChange={(v) => updateField("PaperlessBilling", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Yes">Yes</SelectItem>
                        <SelectItem value="No">No</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Payment Method</Label>
                    <Select
                      value={formData.PaymentMethod}
                      onValueChange={(v) => updateField("PaymentMethod", v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Electronic check">Electronic check</SelectItem>
                        <SelectItem value="Mailed check">Mailed check</SelectItem>
                        <SelectItem value="Bank transfer (automatic)">Bank transfer (automatic)</SelectItem>
                        <SelectItem value="Credit card (automatic)">Credit card (automatic)</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                </div>
              </div>

              <Button type="submit" className="w-full" disabled={isLoading}>
                {isLoading ? (
                  <>
                    <Loader2 className="mr-2 size-4 animate-spin" />
                    Predicting...
                  </>
                ) : (
                  <>
                    <UserSearch className="mr-2 size-4" />
                    Predict Churn
                  </>
                )}
              </Button>
            </form>
          </CardContent>
        </Card>

        {/* Results Card */}
        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>Prediction Result</CardTitle>
              <CardDescription>
                AI-powered churn probability analysis
              </CardDescription>
            </CardHeader>
            <CardContent>
              {error && (
                <div className="flex items-center gap-2 rounded-lg border border-red-200 bg-red-50 p-4 text-red-700 dark:border-red-900 dark:bg-red-950 dark:text-red-400">
                  <AlertCircle className="size-5" />
                  <p className="text-sm">{error}</p>
                </div>
              )}

              {!result && !error && (
                <div className="flex flex-col items-center justify-center py-8 text-center text-muted-foreground">
                  <UserSearch className="mb-3 size-12 opacity-50" />
                  <p className="text-sm">
                    Enter customer details and click &quot;Predict Churn&quot; to see the result
                  </p>
                </div>
              )}

              {result && (
                <div className="space-y-6">
                  {/* Risk Level */}
                  <div className="flex flex-col items-center gap-4 rounded-lg border p-6">
                    {result.risk_level === "High" ? (
                      <AlertTriangle className="size-12 text-red-500" />
                    ) : result.risk_level === "Medium" ? (
                      <AlertCircle className="size-12 text-yellow-500" />
                    ) : (
                      <CheckCircle2 className="size-12 text-green-500" />
                    )}
                    <Badge
                      variant={
                        result.risk_level === "High"
                          ? "destructive"
                          : result.risk_level === "Medium"
                          ? "warning"
                          : "success"
                      }
                      className="px-4 py-1 text-lg"
                    >
                      {result.risk_level} Risk
                    </Badge>
                  </div>

                  {/* Probability */}
                  <div className="space-y-2">
                    <div className="flex justify-between">
                      <span className="text-sm text-muted-foreground">
                        Churn Probability
                      </span>
                      <span className="font-semibold">
                        {(result.churn_probability * 100).toFixed(1)}%
                      </span>
                    </div>
                    <Progress
                      value={result.churn_probability * 100}
                      className={
                        result.churn_probability > 0.7
                          ? "[&>div]:bg-red-500"
                          : result.churn_probability > 0.4
                          ? "[&>div]:bg-yellow-500"
                          : "[&>div]:bg-green-500"
                      }
                    />
                  </div>

                  {/* Details */}
                  <div className="space-y-3 rounded-lg bg-muted/50 p-4">
                    <div className="flex justify-between text-sm">
                      <span className="text-muted-foreground">Customer ID</span>
                      <span className="font-medium">{result.customer_id}</span>
                    </div>
                    <Separator />
                    <div className="flex justify-between text-sm">
                      <span className="text-muted-foreground">Prediction</span>
                      <Badge variant={result.churn_prediction === "Yes" ? "destructive" : "success"}>
                        {result.churn_prediction === "Yes" ? "Will Churn" : "Will Stay"}
                      </Badge>
                    </div>
                    <Separator />
                    <div className="flex justify-between text-sm">
                      <span className="text-muted-foreground">Confidence</span>
                      <span className="font-medium">{result.confidence}</span>
                    </div>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          {/* Tips Card */}
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">💡 Quick Tips</CardTitle>
            </CardHeader>
            <CardContent className="text-sm text-muted-foreground">
              <ul className="space-y-2">
                <li>• Month-to-month contracts have higher churn risk</li>
                <li>• Customers with fiber optic tend to churn more</li>
                <li>• Longer tenure correlates with lower churn</li>
                <li>• Bundled services improve retention</li>
              </ul>
            </CardContent>
          </Card>
        </div>
      </div>
    </AppLayout>
  )
}
